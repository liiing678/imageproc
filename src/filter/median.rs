use crate::definitions::{Image, border_coord};
use crate::geometric_transformations::Border;
use image::{GenericImageView, Pixel};
use std::cmp::{max, min};

/// Applies a median filter of given dimensions to an image. Each output pixel is the median
/// of the pixels in a `(2 * x_radius + 1) * (2 * y_radius + 1)` kernel of pixels in the input image.
///
/// Pads by continuity. Performs O(max(x_radius, y_radius)) operations per pixel.
///
/// # Examples
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use imageproc::filter::median_filter;
///
/// let image = gray_image!(
///     1,   2,   3;
///   200,   6,   7;
///     9, 100,  11
/// );
///
/// // Padding by continuity means that the values we use
/// // for computing medians of boundary pixels are:
/// //
/// //   1     1     2     3     3
/// //      -----------------
/// //   1 |   1     2     3 |   3
/// //
/// // 200 | 200     6     7 |   7
/// //
/// //   9 |   9   100    11 |  11
/// //      -----------------
/// //   9     9   100    11    11
///
/// let filtered = gray_image!(
///     2,  3,  3;
///     9,  7,  7;
///     9, 11, 11
/// );
///
/// assert_pixels_eq!(median_filter(&image, 1, 1), filtered);
/// # }
/// ```
///
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use imageproc::filter::median_filter;
///
/// // Image channels are handled independently.
/// // This example sets the red channel to have the same
/// // contents as the image from the grayscale example,
/// // the green channel to a vertically inverted copy of that
/// // image and the blue channel to be constant.
/// //
/// // See the grayscale image example for an explanation of how
/// // boundary conditions are handled.
///
/// let image = rgb_image!(
///     [  1,   9, 10], [  2, 100,  10], [  3,  11,  10];
///     [200, 200, 10], [  6,   6,  10], [  7,   7,  10];
///     [  9,   1, 10], [100,   2,  10], [ 11,   3,  10]
/// );
///
/// let filtered = rgb_image!(
///     [ 2,  9, 10], [ 3, 11, 10], [ 3, 11, 10];
///     [ 9,  9, 10], [ 7,  7, 10], [ 7,  7, 10];
///     [ 9,  2, 10], [11,  3, 10], [11,  3, 10]
/// );
///
/// assert_pixels_eq!(median_filter(&image, 1, 1), filtered);
/// # }
/// ```
///
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use imageproc::filter::median_filter;
///
/// // This example uses a kernel with x_radius sets to 2
/// // and y_radius sets to 1, which leads to 5 * 3 kernel size.
///
/// let image = gray_image!(
///     1, 2, 3, 4, 5;
///     255, 200, 4, 11, 7;
///     42, 17, 3, 2, 1;
///     9, 100, 11, 13, 14;
///     15, 87, 99, 21, 45
/// );
///
/// let filtered = gray_image!(
///     2, 3, 4, 5, 5;
///     17, 4, 4, 4, 4;
///     42, 13, 11, 11, 7;
///     15, 15, 15, 14, 14;
///     15, 15, 21, 45, 45
/// );
///
/// assert_pixels_eq!(median_filter(&image, 2, 1), filtered);
/// # }
/// ```
#[must_use = "the function does not modify the original image"]
pub fn median_filter<P>(image: &Image<P>, x_radius: u32, y_radius: u32) -> Image<P>
where
    P: Pixel<Subpixel = u8>,
{
    median_filter_with_border(image, x_radius, y_radius, Border::Replicate)
}

/// Applies a median filter of given dimensions to an image, with boundary
/// handling controlled by `border`. Each output pixel is the median of the
/// pixels in a `(2 * x_radius + 1) * (2 * y_radius + 1)` kernel of pixels in
/// the image extended according to `border`.
///
/// For [`Border::Constant`] the constant pixel itself fills out-of-bounds
/// positions of the kernel window. Channels are handled independently.
#[must_use = "the function does not modify the original image"]
pub fn median_filter_with_border<P>(
    image: &Image<P>,
    x_radius: u32,
    y_radius: u32,
    border: Border<P>,
) -> Image<P>
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();

    // Safety note: we rely on image dimensions being non-zero for uncheched indexing to be in bounds
    if width == 0 || height == 0 {
        return image.clone();
    }

    // The sliding histogram implementation below only supports the replicate policy.
    if matches!(border, Border::Replicate) {
        return median_filter_replicate(image, x_radius, y_radius);
    }

    let num_channels = P::CHANNEL_COUNT as usize;
    let window_len = (2 * x_radius + 1) as usize * (2 * y_radius + 1) as usize;
    let mut out = Image::<P>::new(width, height);

    for y in 0..height {
        for x in 0..width {
            let mut neighbors: Vec<[u8; 4]> = Vec::with_capacity(window_len);

            for dy in 0..(2 * y_radius + 1) as i64 {
                let sy = y as i64 + dy - y_radius as i64;
                for dx in 0..(2 * x_radius + 1) as i64 {
                    let sx = x as i64 + dx - x_radius as i64;
                    let sample = match (
                        border_coord(sx, width as i64, &border),
                        border_coord(sy, height as i64, &border),
                    ) {
                        (Some(px), Some(py)) => unsafe {
                            image.unsafe_get_pixel(px as u32, py as u32)
                        },
                        (None, _) | (_, None) => match border {
                            Border::Constant(p) => p,
                            // `border_coord` only returns `None` for a constant border.
                            _ => unreachable!(),
                        },
                    };
                    let mut channels = [0u8; 4];
                    channels[..num_channels].copy_from_slice(sample.channels());
                    neighbors.push(channels);
                }
            }

            let mut result = *out.get_pixel_mut(x, y);
            for c in 0..num_channels {
                let mut values: Vec<u8> = neighbors.iter().map(|p| p[c]).collect();
                values.sort_unstable();
                // Matches the median rule used by `median_filter`: the element
                // at index `len / 2` of the sorted window.
                result.channels_mut()[c] = values[window_len / 2];
            }
            out.put_pixel(x, y, result);
        }
    }

    out
}

fn median_filter_replicate<P>(image: &Image<P>, x_radius: u32, y_radius: u32) -> Image<P>
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();

    // Safety note: we rely on image dimensions being non-zero for uncheched indexing to be in bounds
    if width == 0 || height == 0 {
        return image.clone();
    }

    // Safety note: we perform unchecked indexing in several places after checking at type i32 that a coordinate is in bounds
    if (width + x_radius) > i32::MAX as u32 || (height + y_radius) > i32::MAX as u32 {
        panic!("(width + x_radius) and (height + y_radius) must both be <= i32::MAX");
    }

    let mut out = Image::<P>::new(width, height);
    let mut hist = initialise_histogram_for_top_left_pixel(image, x_radius, y_radius);
    slide_down_column(&mut hist, image, &mut out, 0, x_radius, y_radius);

    for x in 1..width {
        if x % 2 == 0 {
            slide_right(&mut hist, image, x, 0, x_radius, y_radius);
            slide_down_column(&mut hist, image, &mut out, x, x_radius, y_radius);
        } else {
            slide_right(&mut hist, image, x, height - 1, x_radius, y_radius);
            slide_up_column(&mut hist, image, &mut out, x, x_radius, y_radius);
        }
    }
    out
}

fn initialise_histogram_for_top_left_pixel<P>(
    image: &Image<P>,
    x_radius: u32,
    y_radius: u32,
) -> HistSet
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();

    let kernel_size = (2 * x_radius + 1) * (2 * y_radius + 1);
    let num_channels = P::CHANNEL_COUNT;

    let mut hist = HistSet::new(num_channels, kernel_size);
    let rx = x_radius as i32;
    let ry = y_radius as i32;

    for dy in -ry..(ry + 1) {
        // Safety note: 0 <= py <= height - 1
        let py = min(max(0, dy), height as i32 - 1) as u32;

        for dx in -rx..(rx + 1) {
            // Safety note: 0 <= px <= width - 1
            let px = min(max(0, dx), width as i32 - 1) as u32;

            // Safety: px and py are in bounds as explained in the 'Safety note' comments above
            unsafe {
                hist.incr(image, px, py);
            }
        }
    }

    hist
}

fn slide_right<P>(hist: &mut HistSet, image: &Image<P>, x: u32, y: u32, rx: u32, ry: u32)
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();

    // Safety note: unchecked indexing below relies on x and y being in bounds
    assert!(x < width);
    assert!(y < height);

    // Safety note: rx and ry are both >= 0 by construction
    let rx = rx as i32;
    let ry = ry as i32;

    // Safety note: 0 <= prev_x < width - rx - 1 < width
    let prev_x = max(0, x as i32 - rx - 1) as u32;
    // Safety note: 0 <= x + rx <= next_x <= width - 1
    let next_x = min(x as i32 + rx, width as i32 - 1) as u32;

    for dy in -ry..(ry + 1) {
        // Safety note: 0 <= py <= height - 1
        let py = min(max(0, y as i32 + dy), (height - 1) as i32) as u32;

        // Safety: prev_x and py are in bounds based on the 'Safety note' comments above
        unsafe {
            hist.decr(image, prev_x, py);
        }
        // Safety: next_x and py are in bounds based on the 'Safety note' comments above
        unsafe {
            hist.incr(image, next_x, py);
        }
    }
}

fn slide_down_column<P>(
    hist: &mut HistSet,
    image: &Image<P>,
    out: &mut Image<P>,
    x: u32,
    rx: u32,
    ry: u32,
) where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();

    // Safety note: unchecked indexing below relies on x being in bounds
    assert!(x < width);

    // Safety note: rx and ry are both >= 0 by construction
    let rx = rx as i32;
    let ry = ry as i32;

    // Safety: hist.data.len() == P::CHANNEL_COUNT by construction
    unsafe {
        hist.set_to_median(out, x, 0);
    }

    for y in 1..height {
        // Safety note: 0 <= prev_y < height - ry - 1 < height
        let prev_y = max(0, y as i32 - ry - 1) as u32;
        // Safety note: 0 < 1 + ry <= next_y < height
        let next_y = min(y as i32 + ry, height as i32 - 1) as u32;

        for dx in -rx..(rx + 1) {
            // Safety note: 0 <= px < width
            let px = min(max(0, x as i32 + dx), (width - 1) as i32) as u32;

            // Safety: px and prev_y are in bounds based on the 'Safety note' comments above
            unsafe {
                hist.decr(image, px, prev_y);
            }

            // Safety: px and next_y are in bounds based on the 'Safety note' comments above
            unsafe {
                hist.incr(image, px, next_y);
            }
        }

        // Safety: hist.data.len() == P::CHANNEL_COUNT by construction
        unsafe {
            hist.set_to_median(out, x, y);
        }
    }
}

fn slide_up_column<P>(
    hist: &mut HistSet,
    image: &Image<P>,
    out: &mut Image<P>,
    x: u32,
    rx: u32,
    ry: u32,
) where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();

    // Safety note: unchecked indexing below relies on x being in bounds
    assert!(x < width);

    // Safety note: rx and ry are both >= 0 by construction
    let rx = rx as i32;
    let ry = ry as i32;

    // Safety: hist.data.len() == P::CHANNEL_COUNT by construction
    unsafe {
        hist.set_to_median(out, x, height - 1);
    }

    for y in (0..(height - 1)).rev() {
        // Safety note: 0 < ry + 1 <= prev_y <= height - 1
        let prev_y = min(y as i32 + ry + 1, height as i32 - 1) as u32;
        // Safety note: 0 <= next_y < height - 1 - ry < height
        let next_y = max(0, y as i32 - ry) as u32;

        for dx in -rx..(rx + 1) {
            // Safety note: 0 <= px <= width - 1
            let px = min(max(0, x as i32 + dx), (width - 1) as i32) as u32;

            // Safety: px and prev_y are in bounds based on the 'Safety note' comments above
            unsafe {
                hist.decr(image, px, prev_y);
            }
            // Safety: px and next_y are in bounds based on the 'Safety note' comments above
            unsafe {
                hist.incr(image, px, next_y);
            }
        }

        // Safety: hist.data.len() == P::CHANNEL_COUNT by construction
        unsafe {
            hist.set_to_median(out, x, y);
        }
    }
}

// A collection of 256-slot histograms, one per image channel.
// Used to implement median_filter.
struct HistSet {
    // One histogram per image channel.
    data: Vec<[u32; 256]>,
    // Calls to `median` will only return the correct answer
    // if there are `expected_count` entries in the relevant
    // histogram in `data`.
    expected_count: u32,
}

impl HistSet {
    fn new(num_channels: u8, expected_count: u32) -> HistSet {
        HistSet {
            data: vec![[0u32; 256]; num_channels.into()],
            expected_count,
        }
    }

    /// Safety: requires x and y to be within image bounds and P::CHANNEL_COUNT <= self.data.len()
    unsafe fn incr<P>(&mut self, image: &Image<P>, x: u32, y: u32)
    where
        P: Pixel<Subpixel = u8>,
    {
        unsafe {
            let pixel = image.unsafe_get_pixel(x, y);
            let channels = pixel.channels();
            for c in 0..channels.len() {
                let p = *channels.get_unchecked(c) as usize;
                let hist = self.data.get_unchecked_mut(c);
                *hist.get_unchecked_mut(p) += 1;
            }
        }
    }

    /// Safety: requires x and y to be within image bounds and P::CHANNEL_COUNT <= self.data.len()
    unsafe fn decr<P>(&mut self, image: &Image<P>, x: u32, y: u32)
    where
        P: Pixel<Subpixel = u8>,
    {
        unsafe {
            let pixel = image.unsafe_get_pixel(x, y);
            let channels = pixel.channels();
            for c in 0..channels.len() {
                let p = *channels.get_unchecked(c) as usize;
                let hist = self.data.get_unchecked_mut(c);
                *hist.get_unchecked_mut(p) -= 1;
            }
        }
    }

    /// Safety: requires P::CHANNEL_COUNT <= self.data.len()
    unsafe fn set_to_median<P>(&self, image: &mut Image<P>, x: u32, y: u32)
    where
        P: Pixel<Subpixel = u8>,
    {
        unsafe {
            let target = image.get_pixel_mut(x, y);
            let channels = target.channels_mut();
            for c in 0..channels.len() {
                *channels.get_unchecked_mut(c) = self.channel_median(c as u8);
            }
        }
    }

    /// Safety: requires c < self.data.len()
    unsafe fn channel_median(&self, c: u8) -> u8 {
        unsafe {
            let hist = self.data.get_unchecked(c as usize);
            let mut count = 0;
            for i in 0..256 {
                count += *hist.get_unchecked(i);
                if 2 * count >= self.expected_count {
                    return i as u8;
                }
            }
            255
        }
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod benches {
    use super::*;
    use crate::utils::gray_bench_image;
    use test::{Bencher, black_box};

    macro_rules! bench_median_filter {
        ($name:ident, side: $s:expr, x_radius: $rx:expr, y_radius: $ry:expr) => {
            #[bench]
            fn $name(b: &mut Bencher) {
                let image = gray_bench_image($s, $s);
                b.iter(|| {
                    let filtered = median_filter(&image, $rx, $ry);
                    black_box(filtered);
                })
            }
        };
    }

    bench_median_filter!(bench_median_filter_s100_r1, side: 100, x_radius: 1,y_radius: 1);
    bench_median_filter!(bench_median_filter_s100_r4, side: 100, x_radius: 4,y_radius: 4);
    bench_median_filter!(bench_median_filter_s100_r8, side: 100, x_radius: 8,y_radius: 8);

    // benchmark on non-square kernels
    bench_median_filter!(bench_median_filter_s100_rx1_ry4, side: 100, x_radius: 1,y_radius: 4);
    bench_median_filter!(bench_median_filter_s100_rx1_ry8, side: 100, x_radius: 1,y_radius: 8);
    bench_median_filter!(bench_median_filter_s100_rx4_ry8, side: 100, x_radius: 4,y_radius: 1);
    bench_median_filter!(bench_median_filter_s100_rx8_ry1, side: 100, x_radius: 8,y_radius: 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn test_median_filter_border_modes_match_hand_computed_reference() {
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6;
            7, 8, 9);

        // Radius 1 on a 3-wide image: reflect and replicate coincide.
        // Median rule is sorted_window[window_len / 2].
        let expected_replicate = gray_image!(
            2, 3, 3;
            4, 5, 6;
            7, 7, 8);
        // Wrap: every 3x3 window covers the whole image, median 5.
        let expected_wrap = gray_image!(
            5, 5, 5;
            5, 5, 5;
            5, 5, 5);
        // Constant zero: corner windows contain four image values and five
        // zeros, so the median (index 4) is zero.
        let expected_constant = gray_image!(
            0, 2, 0;
            2, 5, 3;
            0, 5, 0);

        assert_pixels_eq!(
            median_filter_with_border(&image, 1, 1, Border::Replicate),
            expected_replicate
        );
        assert_pixels_eq!(
            median_filter_with_border(&image, 1, 1, Border::Reflect),
            expected_replicate
        );
        assert_pixels_eq!(
            median_filter_with_border(&image, 1, 1, Border::Wrap),
            expected_wrap
        );
        assert_pixels_eq!(
            median_filter_with_border(&image, 1, 1, Border::Constant(Luma([0u8]))),
            expected_constant
        );
    }

    #[test]
    fn test_median_filter_reflect_distinguished_from_replicate() {
        // Radius 2 reaches far enough past the edge for reflection to differ
        // from replication. Values below are hand-checked medians of the
        // explicitly extended 5x5 windows (median at index 12 of 25).
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6;
            7, 8, 9);

        let expected_replicate = gray_image!(
            3, 3, 3;
            4, 5, 6;
            7, 7, 7);
        let expected_reflect = gray_image!(
            4, 4, 5;
            5, 5, 5;
            5, 6, 6);
        let expected_wrap = gray_image!(
            6, 6, 5;
            5, 5, 5;
            5, 4, 4);

        assert_pixels_eq!(
            median_filter_with_border(&image, 2, 2, Border::Replicate),
            expected_replicate
        );
        assert_pixels_eq!(
            median_filter_with_border(&image, 2, 2, Border::Reflect),
            expected_reflect
        );
        assert_pixels_eq!(
            median_filter_with_border(&image, 2, 2, Border::Wrap),
            expected_wrap
        );
    }

    #[test]
    fn test_default_median_filter_matches_replicate_border_output() {
        let image = gray_image!(
            1, 2, 3, 4;
            5, 6, 7, 8);

        assert_pixels_eq!(
            median_filter(&image, 1, 1),
            median_filter_with_border(&image, 1, 1, Border::Replicate)
        );
        assert_pixels_eq!(
            median_filter(&image, 2, 1),
            median_filter_with_border(&image, 2, 1, Border::Replicate)
        );
    }

    #[test]
    fn test_median_filter_border_handles_empty_images() {
        let empty = GrayImage::new(0, 0);
        for border in [
            Border::Replicate,
            Border::Reflect,
            Border::Wrap,
            Border::Constant(Luma([0u8])),
        ] {
            assert_pixels_eq!(median_filter_with_border(&empty, 1, 1, border), empty);
        }
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod proptests {
    use super::*;
    use crate::proptest_utils::arbitrary_image;
    use image::{GrayImage, Luma};
    use proptest::prelude::*;
    use std::cmp::{max, min};

    // Reference implementation of median filter - written to be as simple as possible,
    // to validate faster versions against.
    fn reference_median_filter(image: &GrayImage, x_radius: u32, y_radius: u32) -> GrayImage {
        let (width, height) = image.dimensions();

        if width == 0 || height == 0 {
            return image.clone();
        }

        let mut out = GrayImage::new(width, height);
        let x_filter_side = (2 * x_radius + 1) as usize;
        let y_filter_side = (2 * y_radius + 1) as usize;
        let mut neighbors = vec![0u8; x_filter_side * y_filter_side];

        let rx = x_radius as i32;
        let ry = y_radius as i32;

        for y in 0..height {
            for x in 0..width {
                let mut idx = 0;

                for dy in -ry..(ry + 1) {
                    for dx in -rx..(rx + 1) {
                        let px = min(max(0, x as i32 + dx), (width - 1) as i32) as u32;
                        let py = min(max(0, y as i32 + dy), (height - 1) as i32) as u32;

                        neighbors[idx] = image.get_pixel(px, py)[0];

                        idx += 1;
                    }
                }

                neighbors.sort();

                let m = median(&neighbors);
                out.put_pixel(x, y, Luma([m]));
            }
        }

        out
    }

    fn median(sorted: &[u8]) -> u8 {
        let mid = sorted.len() / 2;
        sorted[mid]
    }

    proptest! {
        #[test]
        fn test_median_filter_matches_reference_implementation(image in arbitrary_image::<Luma<u8>>(0..10, 0..10), x_radius in 0_u32..5, y_radius in 0_u32..5) {
            let expected = reference_median_filter(&image, x_radius, y_radius);
            let actual = median_filter(&image, x_radius, y_radius);

            prop_assert_eq!(actual, expected);
        }
    }
}
