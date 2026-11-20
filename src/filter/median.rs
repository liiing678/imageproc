use crate::definitions::Image;
use image::{GenericImageView, Pixel};
use std::cmp::{max, min};

/// Applies a median filter of given dimensions to an image. Each output pixel is the median
/// of the pixels in a `(2 * x_radius + 1) * (2 * y_radius + 1)` kernel of pixels in the input image.
///
/// Pads by continuity.
///
/// For small `x_radius` this performs `O(x_radius)` operations per pixel, using a rolling
/// histogram. For large `x_radius` it uses a constant-time algorithm (per-column histograms
/// with a two-level sliding window histogram) whose per-pixel cost is independent of the
/// kernel size.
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
    let (width, height) = image.dimensions();

    // Safety note: we rely on image dimensions being non-zero for uncheched indexing to be in bounds
    if width == 0 || height == 0 {
        return image.clone();
    }

    // Safety note: we perform unchecked indexing in several places after checking at type i32 that a coordinate is in bounds
    if (width + x_radius) > i32::MAX as u32 || (height + y_radius) > i32::MAX as u32 {
        panic!("(width + x_radius) and (height + y_radius) must both be <= i32::MAX");
    }

    // The rolling histogram implementation performs O(x_radius) work per pixel, while the
    // constant-time implementation performs a fixed amount of work per pixel (updating a
    // 256-bin sliding histogram) that is larger than the rolling histogram's per-pixel cost
    // for small x_radius. Hence we only use the constant-time implementation for large kernels.
    if x_radius >= CT_MIN_X_RADIUS {
        median_filter_constant_time(image, x_radius, y_radius)
    } else {
        median_filter_rolling_histogram(image, x_radius, y_radius)
    }
}

/// The minimum `x_radius` for which `median_filter` uses the constant-time implementation.
const CT_MIN_X_RADIUS: u32 = 16;

fn median_filter_rolling_histogram<P>(image: &Image<P>, x_radius: u32, y_radius: u32) -> Image<P>
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();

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

// The number of bins in the coarse level of the two-level histograms used by
// `median_filter_constant_time`. Each coarse bin covers `256 / COARSE_BINS` intensities.
const COARSE_BINS: usize = 16;
const FINE_BINS: usize = 256;

/// A constant-time (per pixel, independent of the kernel size) median filter, based on
/// "Median Filtering in Constant Time" by Perreault and Hébert.
///
/// Maintains a histogram per image column, covering the `2 * y_radius + 1` rows of the
/// current kernel window, plus a "main" histogram for the window itself, computed as the
/// sum of the column histograms within the window (with edge columns counted multiple
/// times, as we pad by continuity). Moving the window one pixel to the side updates the
/// main histogram by adding one column histogram and subtracting another - O(256) work
/// independent of the kernel size. Moving down one row updates every column histogram by
/// removing one pixel and adding another - O(1) work per pixel amortised.
///
/// The main histogram has two levels (16 coarse bins and 256 fine bins) so that the median
/// can be found in at most 32 iterations.
fn median_filter_constant_time<P>(image: &Image<P>, x_radius: u32, y_radius: u32) -> Image<P>
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();
    let num_channels = P::CHANNEL_COUNT as usize;
    let mut out = Image::<P>::new(width, height);

    // A column histogram contains at most `2 * y_radius + 1` pixels, so u16 counters
    // suffice whenever the kernel height fits in a u16. This halves the memory traffic
    // of the histogram updates.
    let use_u16 = 2 * y_radius < u16::MAX as u32;

    // The implementation works directly on the raw channel buffers, so that the
    // parallel version doesn't need to share `P` between threads.
    let input: &[u8] = image.as_raw();

    #[cfg(feature = "rayon")]
    {
        let bands = num_bands(width, height, y_radius, num_channels, use_u16);
        if bands > 1 {
            use rayon::prelude::*;
            let row_stride = width as usize * num_channels;
            let band_height = height.div_ceil(bands);
            let buf: &mut [u8] = &mut out;
            buf.par_chunks_mut(row_stride * band_height as usize)
                .enumerate()
                .for_each(|(i, chunk)| {
                    let y0 = i as u32 * band_height;
                    let y1 = min(y0 + band_height, height);
                    if use_u16 {
                        median_filter_ct_impl::<u16>(
                            input,
                            chunk,
                            width,
                            height,
                            num_channels,
                            y0,
                            y1,
                            x_radius,
                            y_radius,
                        );
                    } else {
                        median_filter_ct_impl::<u32>(
                            input,
                            chunk,
                            width,
                            height,
                            num_channels,
                            y0,
                            y1,
                            x_radius,
                            y_radius,
                        );
                    }
                });
            return out;
        }
    }

    if use_u16 {
        median_filter_ct_impl::<u16>(
            input,
            &mut out,
            width,
            height,
            num_channels,
            0,
            height,
            x_radius,
            y_radius,
        );
    } else {
        median_filter_ct_impl::<u32>(
            input,
            &mut out,
            width,
            height,
            num_channels,
            0,
            height,
            x_radius,
            y_radius,
        );
    }
    out
}

/// Returns the number of horizontal bands to split the image into for parallel processing.
/// Each band is filtered independently, at the cost of re-initialising the column
/// histograms (covering `2 * y_radius + 1` rows) and a copy of the column histograms.
#[cfg(feature = "rayon")]
fn num_bands(width: u32, height: u32, y_radius: u32, num_channels: usize, use_u16: bool) -> u32 {
    // Don't parallelise small images.
    if (width as u64) * (height as u64) < 128 * 128 {
        return 1;
    }
    let threads = rayon::current_num_threads() as u32;
    // Initialising a band costs roughly `2 * y_radius + 1` rows of column histogram
    // updates, so the useful degree of parallelism scales with the number of kernel
    // heights that fit in the image.
    let kernel_height = 2 * y_radius as u64 + 1;
    let by_work = (3 * height as u64 / kernel_height).max(1) as u32;
    // Each band needs its own set of column histograms; cap their total size at 256MB.
    let counter_size = if use_u16 { 2u64 } else { 4u64 };
    let bytes_per_band =
        width as u64 * num_channels as u64 * (FINE_BINS + COARSE_BINS) as u64 * counter_size;
    let by_memory = max((256 * 1024 * 1024 / bytes_per_band.max(1)) as u32, 1);
    min(threads, min(by_work, by_memory))
}

/// Counter type for the per-column histograms used by the constant-time median filter.
trait ColCount: Copy + Default + Send + Sync {
    fn as_u32(self) -> u32;
    fn incr(&mut self);
    fn decr(&mut self);
}

impl ColCount for u16 {
    #[inline]
    fn as_u32(self) -> u32 {
        self as u32
    }
    #[inline]
    fn incr(&mut self) {
        *self += 1;
    }
    #[inline]
    fn decr(&mut self) {
        *self -= 1;
    }
}

impl ColCount for u32 {
    #[inline]
    fn as_u32(self) -> u32 {
        self
    }
    #[inline]
    fn incr(&mut self) {
        *self += 1;
    }
    #[inline]
    fn decr(&mut self) {
        *self -= 1;
    }
}

/// Filters rows `y0..y1` of `input`, writing row `y` of the image to row `y - y0` of
/// `out` (which must hold exactly rows `y0..y1`). `input` and `out` are the raw
/// interleaved channel buffers of images of dimensions `width * height` (for `input`)
/// and `width * (y1 - y0)` (for `out`).
#[allow(clippy::too_many_arguments)]
fn median_filter_ct_impl<C: ColCount>(
    input: &[u8],
    out: &mut [u8],
    width: u32,
    height: u32,
    num_channels: usize,
    y0: u32,
    y1: u32,
    x_radius: u32,
    y_radius: u32,
) {
    let kernel_size = (2 * x_radius + 1) * (2 * y_radius + 1);
    // The median is the smallest intensity whose cumulative bin count reaches this value.
    // kernel_size is odd, so this is (kernel_size + 1) / 2.
    let median_count = kernel_size / 2 + 1;

    let rx = x_radius as i32;
    let ry = y_radius as i32;
    let w = width as i32;
    let h = height as i32;
    let row_stride = width as usize * num_channels;

    // One histogram per (column, channel) pair, indexed by `x * num_channels + c`.
    let mut col_fine = vec![[C::default(); FINE_BINS]; width as usize * num_channels];
    let mut col_coarse = vec![[C::default(); COARSE_BINS]; width as usize * num_channels];
    // One histogram per channel for the current kernel window.
    let mut main_fine = vec![[0u32; FINE_BINS]; num_channels];
    let mut main_coarse = vec![[0u32; COARSE_BINS]; num_channels];

    // Initialise the column histograms for the window centred on row y0.
    for x in 0..width as usize {
        for dy in -ry..=ry {
            let py = min(max(y0 as i32 + dy, 0), h - 1) as u32;
            let base = py as usize * row_stride + x * num_channels;
            for c in 0..num_channels {
                let v = input[base + c] as usize;
                let i = x * num_channels + c;
                col_fine[i][v].incr();
                col_coarse[i][v / (FINE_BINS / COARSE_BINS)].incr();
            }
        }
    }

    // Initialise the main histogram for the window centred on (0, y0).
    for x in 0..w {
        let m = column_multiplicity(x, 0, rx, w);
        if m > 0 {
            add_column_to_main_scaled(
                &col_fine,
                &col_coarse,
                &mut main_fine,
                &mut main_coarse,
                x as usize,
                num_channels,
                m,
            );
        }
    }

    // The column that the main histogram's window is currently centred on.
    let mut cx: i32 = 0;

    for y in y0..y1 {
        if y > y0 {
            // Move the window down one row: remove the row leaving the window and add the
            // row entering it, both in every column histogram and (weighted by each
            // column's multiplicity in the window) in the main histogram.
            let row_out = min(max(y as i32 - ry - 1, 0), h - 1) as usize * row_stride;
            let row_in = min(max(y as i32 + ry, 0), h - 1) as usize * row_stride;

            for x in 0..width as usize {
                let m = column_multiplicity(x as i32, cx, rx, w);
                let base = x * num_channels;

                for c in 0..num_channels {
                    let v_out = input[row_out + base + c] as usize;
                    let v_in = input[row_in + base + c] as usize;
                    let i = base + c;

                    col_fine[i][v_out].decr();
                    col_coarse[i][v_out / (FINE_BINS / COARSE_BINS)].decr();
                    col_fine[i][v_in].incr();
                    col_coarse[i][v_in / (FINE_BINS / COARSE_BINS)].incr();

                    if m > 0 {
                        main_fine[c][v_out] -= m;
                        main_coarse[c][v_out / (FINE_BINS / COARSE_BINS)] -= m;
                        main_fine[c][v_in] += m;
                        main_coarse[c][v_in / (FINE_BINS / COARSE_BINS)] += m;
                    }
                }
            }
        }

        // Sweep across the row, alternating direction between rows so that the main
        // histogram never needs to be rebuilt from scratch.
        let left_to_right = (y - y0).is_multiple_of(2);
        let out_row = (y - y0) as usize * row_stride;
        let mut x = if left_to_right { 0 } else { width - 1 };
        loop {
            set_to_median(
                &main_fine,
                &main_coarse,
                out,
                out_row + x as usize * num_channels,
                median_count,
            );

            if left_to_right {
                if x + 1 == width {
                    break;
                }
                // Move the window right: the column leaving the window is x - rx and the
                // column entering it is x + 1 + rx (both clamped to the image).
                let leave = min(max(x as i32 - rx, 0), w - 1);
                let enter = min(max(x as i32 + 1 + rx, 0), w - 1);
                if leave != enter {
                    shift_main(
                        &col_fine,
                        &col_coarse,
                        &mut main_fine,
                        &mut main_coarse,
                        enter as usize,
                        leave as usize,
                        num_channels,
                    );
                }
                x += 1;
            } else {
                if x == 0 {
                    break;
                }
                // Move the window left: the column leaving the window is x + rx and the
                // column entering it is x - 1 - rx (both clamped to the image).
                let leave = min(max(x as i32 + rx, 0), w - 1);
                let enter = min(max(x as i32 - 1 - rx, 0), w - 1);
                if leave != enter {
                    shift_main(
                        &col_fine,
                        &col_coarse,
                        &mut main_fine,
                        &mut main_coarse,
                        enter as usize,
                        leave as usize,
                        num_channels,
                    );
                }
                x -= 1;
            }
        }
        cx = x as i32;
    }
}

/// Returns the number of times column `x` appears in a window of `2 * radius + 1` columns
/// centred on `center`, when indices outside `0..width` are clamped to the image bounds
/// (padding by continuity).
fn column_multiplicity(x: i32, center: i32, radius: i32, width: i32) -> u32 {
    let lo = center - radius;
    let hi = center + radius;

    let mut m = 0u32;
    if x == 0 {
        // Indices in `lo..=hi` that clamp to 0, i.e. those <= 0.
        m += max(min(hi, 0) - lo + 1, 0) as u32;
    }
    if x == width - 1 {
        // Indices in `lo..=hi` that clamp to width - 1, i.e. those >= width - 1. When
        // width == 1 the index 0 was already counted above, so start from 1.
        let first = max(lo, max(width - 1, 1));
        m += max(hi - first + 1, 0) as u32;
    }
    if x > 0 && x < width - 1 && lo <= x && x <= hi {
        m += 1;
    }
    m
}

/// Shifts the main histogram one column to the side: adds the histogram of the column
/// entering the window and subtracts that of the column leaving it, in a single pass.
fn shift_main<C: ColCount>(
    col_fine: &[[C; FINE_BINS]],
    col_coarse: &[[C; COARSE_BINS]],
    main_fine: &mut [[u32; FINE_BINS]],
    main_coarse: &mut [[u32; COARSE_BINS]],
    enter: usize,
    leave: usize,
    num_channels: usize,
) {
    for c in 0..num_channels {
        let e = enter * num_channels + c;
        let l = leave * num_channels + c;
        for b in 0..FINE_BINS {
            main_fine[c][b] = main_fine[c][b]
                .wrapping_add(col_fine[e][b].as_u32())
                .wrapping_sub(col_fine[l][b].as_u32());
        }
        for b in 0..COARSE_BINS {
            main_coarse[c][b] = main_coarse[c][b]
                .wrapping_add(col_coarse[e][b].as_u32())
                .wrapping_sub(col_coarse[l][b].as_u32());
        }
    }
}

/// Adds `scale` times the histogram of column `x` to the main histogram.
fn add_column_to_main_scaled<C: ColCount>(
    col_fine: &[[C; FINE_BINS]],
    col_coarse: &[[C; COARSE_BINS]],
    main_fine: &mut [[u32; FINE_BINS]],
    main_coarse: &mut [[u32; COARSE_BINS]],
    x: usize,
    num_channels: usize,
    scale: u32,
) {
    for c in 0..num_channels {
        let i = x * num_channels + c;
        for b in 0..FINE_BINS {
            main_fine[c][b] += scale * col_fine[i][b].as_u32();
        }
        for b in 0..COARSE_BINS {
            main_coarse[c][b] += scale * col_coarse[i][b].as_u32();
        }
    }
}

/// Writes the per-channel medians of the main histogram to `out` at channel offset
/// `out_index`.
fn set_to_median(
    main_fine: &[[u32; FINE_BINS]],
    main_coarse: &[[u32; COARSE_BINS]],
    out: &mut [u8],
    out_index: usize,
    median_count: u32,
) {
    for c in 0..main_fine.len() {
        out[out_index + c] = channel_median(&main_fine[c], &main_coarse[c], median_count);
    }
}

/// Returns the smallest intensity whose cumulative bin count is at least `median_count`.
fn channel_median(fine: &[u32; FINE_BINS], coarse: &[u32; COARSE_BINS], median_count: u32) -> u8 {
    let mut count = 0;
    let mut coarse_bin = 0;
    while coarse_bin < COARSE_BINS {
        if count + coarse[coarse_bin] >= median_count {
            break;
        }
        count += coarse[coarse_bin];
        coarse_bin += 1;
    }

    let mut i = coarse_bin * (FINE_BINS / COARSE_BINS);
    loop {
        count += fine[i];
        if count >= median_count {
            return i as u8;
        }
        i += 1;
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

    // large kernels
    bench_median_filter!(bench_median_filter_s512_r32, side: 512, x_radius: 32,y_radius: 32);
    bench_median_filter!(bench_median_filter_s512_r128, side: 512, x_radius: 128,y_radius: 128);

    // benchmark on non-square kernels
    bench_median_filter!(bench_median_filter_s100_rx1_ry4, side: 100, x_radius: 1,y_radius: 4);
    bench_median_filter!(bench_median_filter_s100_rx1_ry8, side: 100, x_radius: 1,y_radius: 8);
    bench_median_filter!(bench_median_filter_s100_rx4_ry8, side: 100, x_radius: 4,y_radius: 1);
    bench_median_filter!(bench_median_filter_s100_rx8_ry1, side: 100, x_radius: 8,y_radius: 1);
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

        // Exercise the constant-time implementation (used for x_radius >= CT_MIN_X_RADIUS)
        // as well as the rolling histogram implementation, including radii larger than
        // the image itself.
        #[test]
        fn test_median_filter_matches_reference_implementation_large_radii(image in arbitrary_image::<Luma<u8>>(0..12, 0..12), x_radius in 0_u32..20, y_radius in 0_u32..20) {
            let expected = reference_median_filter(&image, x_radius, y_radius);
            let actual = median_filter(&image, x_radius, y_radius);

            prop_assert_eq!(actual, expected);
        }

        // The constant-time implementation must produce exactly the same output as the
        // rolling histogram implementation.
        #[test]
        fn test_median_filter_implementations_agree_proptest(image in arbitrary_image::<Luma<u8>>(0..14, 0..14), x_radius in 16_u32..40, y_radius in 0_u32..40) {
            // median_filter_rolling_histogram relies on non-zero image dimensions;
            // the empty-image case is handled by the public median_filter.
            prop_assume!(image.width() > 0 && image.height() > 0);

            let expected = median_filter_rolling_histogram(&image, x_radius, y_radius);
            let actual = median_filter(&image, x_radius, y_radius);

            prop_assert_eq!(actual, expected);
        }
    }

    #[test]
    fn test_median_filter_constant_time_handles_channels_independently() {
        use image::{Rgb, RgbImage};

        let (width, height) = (13, 11);
        let mut image = RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                image.put_pixel(
                    x,
                    y,
                    Rgb([
                        (x * 37 + y * 101 + 13) as u8,
                        (x * 91 + y * 17 + 200) as u8,
                        (x * 53 + y * 29 + 7) as u8,
                    ]),
                );
            }
        }

        // Both of these take the constant-time code path (x_radius >= CT_MIN_X_RADIUS).
        for (x_radius, y_radius) in [(8, 8), (30, 12)] {
            let actual = median_filter(&image, x_radius, y_radius);

            // Filtering each channel separately as a grayscale image must give the
            // same result as filtering the color image.
            for c in 0..3 {
                let mut channel = GrayImage::new(width, height);
                for y in 0..height {
                    for x in 0..width {
                        channel.put_pixel(x, y, Luma([image.get_pixel(x, y)[c]]));
                    }
                }
                let expected = median_filter(&channel, x_radius, y_radius);
                for y in 0..height {
                    for x in 0..width {
                        assert_eq!(
                            actual.get_pixel(x, y)[c],
                            expected.get_pixel(x, y)[0],
                            "channel {c} mismatch at ({x}, {y}) for radii ({x_radius}, {y_radius})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_median_filter_implementations_agree() {
        // The constant-time implementation (used for large x_radius, and parallelised
        // over bands for large images) must produce exactly the same output as the
        // rolling histogram implementation (used for small x_radius).
        let (width, height) = (200, 160);
        let mut image = GrayImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                image.put_pixel(x, y, Luma([(x * 73 + y * 149 + x * y) as u8]));
            }
        }
        for (x_radius, y_radius) in [(16, 16), (64, 40), (100, 7), (16, 0), (200, 200)] {
            let expected = median_filter_rolling_histogram(&image, x_radius, y_radius);
            let actual = median_filter(&image, x_radius, y_radius);
            assert_eq!(
                actual, expected,
                "mismatch for radii ({x_radius}, {y_radius})"
            );
        }
    }

    #[test]
    fn test_median_filter_parallel_bands_match_reference() {
        // Large enough to trigger the parallel (multi-band) code path, with
        // x_radius >= CT_MIN_X_RADIUS to select the constant-time implementation.
        let (width, height) = (150, 130);
        let mut image = GrayImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                image.put_pixel(x, y, Luma([(x * 73 + y * 149 + x * y) as u8]));
            }
        }
        for (x_radius, y_radius) in [(16, 16), (40, 5), (16, 0)] {
            let expected = reference_median_filter(&image, x_radius, y_radius);
            let actual = median_filter(&image, x_radius, y_radius);
            assert_eq!(
                actual, expected,
                "mismatch for radii ({x_radius}, {y_radius})"
            );
        }
    }

    #[test]
    fn test_median_filter_constant_time_band_splits_match_single_band() {
        // Splitting the rows into bands (as the parallel implementation does) must give
        // the same result as processing all rows in one go.
        let (width, height) = (60, 50);
        let mut image = GrayImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                image.put_pixel(x, y, Luma([(x * 31 + y * 57 + 5) as u8]));
            }
        }
        let input: &[u8] = image.as_raw();

        for (x_radius, y_radius) in [(16, 3), (20, 20), (30, 0)] {
            let mut expected = vec![0u8; (width * height) as usize];
            median_filter_ct_impl::<u16>(
                input,
                &mut expected,
                width,
                height,
                1,
                0,
                height,
                x_radius,
                y_radius,
            );

            // Two and three unevenly sized bands.
            for splits in [&[0, 17, height][..], &[0, 3, 41, height][..]] {
                let mut actual = vec![0u8; (width * height) as usize];
                for w in splits.windows(2) {
                    let (y0, y1) = (w[0], w[1]);
                    let row_stride = width as usize;
                    median_filter_ct_impl::<u16>(
                        input,
                        &mut actual[y0 as usize * row_stride..y1 as usize * row_stride],
                        width,
                        height,
                        1,
                        y0,
                        y1,
                        x_radius,
                        y_radius,
                    );
                }
                assert_eq!(
                    actual, expected,
                    "band split {splits:?} mismatch for radii ({x_radius}, {y_radius})"
                );
            }
        }
    }

    #[test]
    fn test_median_filter_constant_time_u32_counters() {
        // A kernel height exceeding u16::MAX takes the u32 counter code path.
        let (width, height) = (3, 2);
        let mut image = GrayImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                image.put_pixel(x, y, Luma([(x * 91 + y * 37 + 11) as u8]));
            }
        }
        let (x_radius, y_radius) = (16, 40000);
        let expected = reference_median_filter(&image, x_radius, y_radius);
        let actual = median_filter(&image, x_radius, y_radius);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_median_filter_constant_time_degenerate_shapes() {
        // Radii much larger than the image, single-pixel and single-row/column images.
        // All of these take the constant-time code path (x_radius >= CT_MIN_X_RADIUS).
        for (width, height) in [(1, 1), (1, 7), (7, 1), (3, 3), (2, 9), (9, 2)] {
            let mut image = GrayImage::new(width, height);
            for y in 0..height {
                for x in 0..width {
                    image.put_pixel(x, y, Luma([(x * 37 + y * 101 + 13) as u8]));
                }
            }
            for (x_radius, y_radius) in [(8, 8), (50, 3), (8, 0), (0, 50), (200, 200)] {
                let expected = reference_median_filter(&image, x_radius, y_radius);
                let actual = median_filter(&image, x_radius, y_radius);
                assert_eq!(
                    actual, expected,
                    "mismatch for {width}x{height} image with radii ({x_radius}, {y_radius})"
                );
            }
        }
    }
}
