//! VP9 video.

mod bits;
mod block;
mod decoder;
mod draw;
mod filter;
mod grid;
mod header;
mod picture;
mod pool;
mod predict;
mod probabilities;
mod sample;
mod tables;
mod tile;
mod transform;

pub use decoder::Decoder;
pub(crate) use picture::Picture;

/// Swaps the rows and columns of a square with 8 rows.
fn transpose<T: Copy + Default>(input: &[T; 64], output: &mut [T; 64]) {
    let (mut first, mut second) = ([T::default(); 64], [T::default(); 64]);
    interleave(input, &mut first);
    interleave(&first, &mut second);
    interleave(&second, output);
}

/// The same for rows that are not next to each other.
#[inline(always)]
fn transpose_rows<'a, T: Copy + Default + 'a>(rows: impl Fn(usize) -> &'a [T; 8]) -> [T; 64] {
    let (mut first, mut second) = ([T::default(); 64], [T::default(); 64]);
    // This is what `interleave` does. Collecting the rows for it would take longer, because the
    // processor has to wait if it reads more at once than was written.
    for (i, output) in first.chunks_exact_mut(16).enumerate() {
        interleave_rows(rows(i), rows(i + 4), output.first_chunk_mut().expect("16 is right"));
    }
    interleave(&first, &mut second);
    interleave(&second, &mut first);
    first
}

#[inline(always)]
fn interleave_rows<T: Copy>(a: &[T; 8], b: &[T; 8], output: &mut [T; 16]) {
    for i in 0..8 {
        output[2 * i] = a[i];
        output[2 * i + 1] = b[i];
    }
}

/// Mixes the first half with the second half. Doing this three times is the same as swapping rows
/// and columns. It is a separate function because the compiler then uses vector instructions.
#[inline(never)]
fn interleave<T: Copy>(input: &[T; 64], output: &mut [T; 64]) {
    for i in 0..32 {
        output[2 * i] = input[i];
        output[2 * i + 1] = input[i + 32];
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn transpose() {
        let mut columns = [0; 64];
        super::transpose(&std::array::from_fn(|i| i), &mut columns);
        assert!((0..64).all(|i| columns[i % 8 * 8 + i / 8] == i));
    }
}
