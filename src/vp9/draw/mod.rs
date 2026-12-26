//! Making the samples of a frame, after everything about its blocks has been read.
//!
//! Each row of superblocks is a task of its own, so several threads can work on a frame. A row
//! needs very little from the one above: the last line for predicting intra blocks, and the last
//! few lines for the loop filter.

mod painter;

use super::filter::{Edges, LoopFilter};
use super::grid::Grid;
use super::header::FrameHeader;
use super::picture::{Picture, BAND_OFFSET};
use super::pool::{lock, wait, Pool, Queue};
use super::predict::inter::Scale;
use super::sample::Sample;
use super::tile::{Plan, SUPERBLOCK};
use super::transform::Coefficients;
use painter::Painter;
pub(crate) use painter::Predictions;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};

/// How far the filter for the next superblock changes samples of the current one, in units of 8 luma
/// samples. For color planes with half the width, these are 8 samples.
const REACH: usize = 2;

/// A frame whose samples are being made.
pub(crate) struct Drawing<S> {
    pub header: FrameHeader,
    /// The reference frames by their numbers. The first is not used.
    pub references: [Option<Arc<Picture>>; 4],
    pub scales: [Scale; 4],
    filter: LoopFilter,
    /// What each row of superblocks leaves behind for the next one.
    handovers: Vec<Handover<S>>,
    picture: Arc<Picture>,
    queue: Arc<Queue>,
}

/// Memory that a thread uses again for each row.
#[derive(Default)]
pub(crate) struct Scratch {
    /// What the loop filter needs to know about the blocks of the row.
    edges: Grid<Edges>,
    /// For samples with 8 bits
    bytes: Predictions<u8>,
    /// For samples with more bits
    words: Predictions<u16>,
    coefficients: Coefficients,
}

/// What a row of superblocks leaves behind for the next one.
#[derive(Default)]
struct Handover<S> {
    state: Mutex<HandoverState<S>>,
    changed: Condvar,
}

#[derive(Default)]
struct HandoverState<S> {
    /// The last line of each plane before the loop filter.
    line: Lines<S>,
    /// The last lines of each plane, with all edges smoothed except for the one below.
    tail: Lines<S>,
    has_failed: bool,
}

/// Lines of all planes that are there from the left up to some column.
#[derive(Default)]
struct Lines<S> {
    /// How much is there, in units of 8 luma samples.
    ready: usize,
    planes: Vec<Grid<S>>,
}

/// Which lines rows hand over.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Line,
    Tail,
}

impl Part {
    /// How many lines these are in a plane.
    fn count(self, shift_y: usize) -> usize {
        match self {
            Part::Line => 1,
            Part::Tail => BAND_OFFSET >> shift_y,
        }
    }

    fn of<S>(self, state: &mut HandoverState<S>) -> &mut Lines<S> {
        match self {
            Part::Line => &mut state.line,
            Part::Tail => &mut state.tail,
        }
    }
}

/// Lets the others know if a thread panics, so that they do not wait forever.
struct FailureGuard<'a, S>(&'a Drawing<S>, usize);

impl<S> Drop for FailureGuard<'_, S> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let handover = &self.0.handovers[self.1];
            lock(&handover.state).has_failed = true;
            handover.changed.notify_all();
            self.0.picture.fail();
        }
    }
}

impl<S: Sample> Drawing<S> {
    pub fn new(
        header: FrameHeader,
        references: [Option<Arc<Picture>>; 4],
        scales: [Scale; 4],
        picture: Arc<Picture>,
        queue: &Arc<Queue>,
    ) -> Self {
        Drawing {
            filter: LoopFilter::new(&header),
            handovers: (0..picture.band_count()).map(|_| Handover::default()).collect(),
            header,
            references,
            scales,
            picture,
            queue: queue.clone(),
        }
    }

    /// Adds a task for each row of superblocks.
    pub fn start(self, plans: Vec<Vec<Plan>>, pool: &Pool) {
        let drawing = Arc::new(self);
        for (row, plans) in plans.into_iter().enumerate() {
            let drawing = drawing.clone();
            pool.add(Box::new(move |scratch| {
                drawing.draw_row(row, &plans, scratch);
                drawing.queue.keep_plans(plans, drawing.handovers.len());
            }));
        }
    }

    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        self.picture.shifts(plane)
    }

    /// The first line of a row of superblocks in a plane
    fn first_line(row: usize, shift_y: usize) -> usize {
        (row * SUPERBLOCK * 8) >> shift_y
    }

    fn draw_row(&self, row: usize, plans: &[Plan], scratch: &mut Scratch) {
        let _guard = FailureGuard(self, row);
        let width = self.header.size.columns;
        if scratch.edges.columns().len() != width {
            scratch.edges = Grid::new(0..SUPERBLOCK, 0..width, Edges::default());
        }
        scratch.edges.move_to(row * SUPERBLOCK, 0);
        let mut planes = self.make_room(row);
        let mut painter = Painter::new(self, row, &mut planes, scratch);
        plans.iter().for_each(|plan| painter.draw(plan));

        let mut known = 0;
        let mut finished = 0;
        for column in (0..width).step_by(SUPERBLOCK) {
            let end = (column + SUPERBLOCK).min(width);
            if row > 0 && known < end {
                known = self.take(Part::Tail, row, &mut planes, known, end);
            }
            if self.filter.is_used() {
                let place = (row * SUPERBLOCK, column);
                self.filter.filter_superblock(&self.header, &scratch.edges, &mut planes, place);
            }
            let ready = if end == width { width } else { end - REACH };
            self.hand_over(Part::Tail, row, &planes, finished..ready);
            finished = ready;
        }
        self.picture.finish_band(row, planes);
    }

    /// Gives memory for the samples of a row and some lines above. Later it becomes a band of the
    /// picture.
    fn make_room(&self, row: usize) -> Vec<Grid<S>> {
        let plane = |plane: usize| {
            let (shift_x, shift_y) = self.shifts(plane);
            let above = Part::Tail.count(shift_y);
            let height = above + ((SUPERBLOCK * 8) >> shift_y);
            // Blocks can reach behind the edge of the frame.
            let width = (self.header.size.columns.next_multiple_of(SUPERBLOCK) * 8) >> shift_x;
            let mut samples =
                Grid::from_data(0..height, 0..width, self.queue.buffer(height * width));
            samples.move_to(Self::first_line(row, shift_y), above);
            samples
        };
        (0..3).map(plane).collect()
    }

    /// Keeps lines from the end of a row for the one below. The columns are in units of 8 luma
    /// samples.
    fn hand_over(&self, part: Part, row: usize, planes: &[Grid<S>], columns: Range<usize>) {
        if row + 1 == self.handovers.len() {
            return;
        }
        let handover = &self.handovers[row];
        let mut state = lock(&handover.state);
        let lines = part.of(&mut state);
        for (plane, samples) in planes.iter().enumerate() {
            let (shift_x, shift_y) = self.shifts(plane);
            let end = Self::first_line(row + 1, shift_y);
            let rows = end - part.count(shift_y)..end;
            if lines.planes.len() == plane {
                let width = 0..self.picture.band_width(shift_x);
                lines.planes.push(Grid::new(rows.clone(), width, S::default()));
            }
            let columns = plane_columns(columns.clone(), shift_x);
            for row in rows {
                let samples = samples.row(row, columns.clone());
                lines.planes[plane].row_mut(row, columns.clone()).copy_from_slice(samples);
            }
        }
        lines.ready = columns.end;
        drop(state);
        handover.changed.notify_all();
    }

    /// Copies lines from the row above, from where they are known to at least `end`. Returns how
    /// much is known now.
    fn take(
        &self,
        part: Part,
        row: usize,
        planes: &mut [Grid<S>],
        known: usize,
        end: usize,
    ) -> usize {
        let handover = &self.handovers[row - 1];
        let mut state = lock(&handover.state);
        while part.of(&mut state).ready < end {
            assert!(!state.has_failed, "another thread of the decoder has panicked");
            state = wait(&handover.changed, state);
        }
        let lines = part.of(&mut state);
        let end = lines.ready;
        for (plane, (samples, lines)) in planes.iter_mut().zip(&lines.planes).enumerate() {
            let shift_x = self.shifts(plane).0;
            let columns = plane_columns(known..end, shift_x);
            for row in lines.rows() {
                let line = lines.row(row, columns.clone());
                samples.row_mut(row, columns.clone()).copy_from_slice(line);
            }
        }
        end
    }
}

/// Turns columns in units of 8 luma samples into those of a plane.
fn plane_columns(columns: Range<usize>, shift_x: usize) -> Range<usize> {
    (columns.start * 8) >> shift_x..(columns.end * 8) >> shift_x
}
