//! Two-dimensional arrays that may cover only a part of the frame.

use std::ops::{Index, IndexMut, Range};

/// A rectangular part of a frame. Positions are always those within the frame, so the code for
/// tiles can ignore where the tile is.
#[derive(Clone, Debug, Default)]
pub(crate) struct Grid<T> {
    data: Vec<T>,
    stride: usize,
    /// Where the array starts. With a border above the frame this can be a wrapped negative number.
    first_row: usize,
    first_column: usize,
}

impl<T: Copy> Grid<T> {
    pub fn new(rows: Range<usize>, columns: Range<usize>, value: T) -> Self {
        Grid {
            data: vec![value; rows.len() * columns.len()],
            stride: columns.len(),
            first_row: rows.start,
            first_column: columns.start,
        }
    }

    /// Uses the array for other rows, which start `border` rows before `row`.
    pub fn move_to(&mut self, row: usize, border: usize) {
        self.first_row = row.wrapping_sub(border);
    }

    /// The place of a value in `data`. The position may lie in the border.
    #[inline]
    pub fn index(&self, row: usize, column: usize) -> usize {
        let row = row.wrapping_sub(self.first_row);
        row.wrapping_mul(self.stride).wrapping_add(column.wrapping_sub(self.first_column))
    }

    /// All values, row after row.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Makes an array from its values.
    pub fn from_data(rows: Range<usize>, columns: Range<usize>, data: Vec<T>) -> Self {
        debug_assert_eq!(data.len(), rows.len() * columns.len());
        Grid { data, stride: columns.len(), first_row: rows.start, first_column: columns.start }
    }

    /// Makes an array for the same part of the frame from other values.
    pub fn with_data<U>(&self, data: Vec<U>) -> Grid<U> {
        debug_assert_eq!(data.len(), self.data.len());
        let &Grid { stride, first_row, first_column, .. } = self;
        Grid { data, stride, first_row, first_column }
    }

    pub fn into_data(self) -> Vec<T> {
        self.data
    }

    pub fn columns(&self) -> Range<usize> {
        self.first_column..self.first_column + self.stride
    }

    pub fn rows(&self) -> Range<usize> {
        self.first_row..self.first_row + self.data.len() / self.stride.max(1)
    }

    /// The distance between a value and the one below it in `tail` and `tail_mut`.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Everything from a position to the end of the array, row after row.
    #[inline]
    pub fn tail(&self, row: usize, column: usize) -> &[T] {
        &self.data[self.index(row, column)..]
    }

    #[inline]
    pub fn tail_mut(&mut self, row: usize, column: usize) -> &mut [T] {
        let index = self.index(row, column);
        &mut self.data[index..]
    }

    /// Part of a row.
    #[inline]
    pub fn row(&self, row: usize, columns: Range<usize>) -> &[T] {
        let index = self.index(row, columns.start);
        &self.data[index..index + columns.len()]
    }

    #[inline]
    pub fn row_mut(&mut self, row: usize, columns: Range<usize>) -> &mut [T] {
        let index = self.index(row, columns.start);
        &mut self.data[index..index + columns.len()]
    }

    pub fn fill(&mut self, rows: Range<usize>, columns: Range<usize>, value: T) {
        for row in rows {
            self.row_mut(row, columns.clone()).fill(value);
        }
    }
}

impl<T: Copy> Index<(usize, usize)> for Grid<T> {
    type Output = T;

    /// The value at a row and column.
    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &T {
        &self.data[self.index(row, column)]
    }
}

impl<T: Copy> IndexMut<(usize, usize)> for Grid<T> {
    #[inline]
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut T {
        let index = self.index(row, column);
        &mut self.data[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions() {
        let mut part = Grid::new(2..4, 3..6, 1);
        part[(3, 5)] = 7;
        part.fill(2..3, 3..5, 9);
        assert_eq!(part.row(2, 3..6), [9, 9, 1]);
        assert_eq!(part.tail(3, 4), [1, 7]);
    }

    #[test]
    fn border() {
        let mut grid = Grid::new(0..4, 0..3, 0);
        grid.move_to(0, 1);
        grid[(0, 0)] = 5;
        assert_eq!(grid.index(0usize.wrapping_sub(1), 0), 0);
        grid.move_to(64, 1);
        assert_eq!(grid[(64, 0)], 5);
    }
}
