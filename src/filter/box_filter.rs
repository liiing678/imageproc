use image::{GenericImage, GenericImageView, GrayImage, Luma};

use crate::{
    definitions::{Image, border_coord},
    geometric_transformations::Border,
    integral_image::{column_running_sum, row_running_sum},
};

/// Convolves an 8bpp grayscale image with a kernel of width (2 * `x_radius` + 1)
/// and height (2 * `y_radius` + 1) whose entries are equal and
/// sum to one. i.e. each output pixel is the unweighted mean of
/// a rectangular region surrounding its corresponding input pixel.
/// We handle locations where the kernel would extend past the image's
/// boundary by treating the image as if its boundary pixels were
/// repeated indefinitely, i.e. as if with [`Border::Replicate`].
// TODO: for small kernels we probably want to do the convolution
// TODO: directly instead of using an integral image.
// TODO: more formats!
#[must_use = "the function does not modify the original image"]
pub fn box_filter(image: &GrayImage, x_radius: u32, y_radius: u32) -> Image<Luma<u8>> {
    box_filter_with_border(image, x_radius, y_radius, Border::Replicate)
}

/// Convolves an 8bpp grayscale image with a kernel of width (2 * `x_radius` + 1)
/// and height (2 * `y_radius` + 1) whose entries are equal and sum to one,
/// with boundary handling controlled by `border`.
///
/// The mean of the kernel window is taken after extending the image according
/// to `border`. As in [`box_filter`], each one-dimensional pass truncates its
/// integer mean before the other pass runs.
#[must_use = "the function does not modify the original image"]
pub fn box_filter_with_border(
    image: &GrayImage,
    x_radius: u32,
    y_radius: u32,
    border: Border<Luma<u8>>,
) -> Image<Luma<u8>> {
    let (width, height) = image.dimensions();
    let mut out = Image::new(width, height);
    if width == 0 || height == 0 {
        return out;
    }

    // The running-sum implementation below only supports the replicate policy.
    if matches!(border, Border::Replicate) {
        return box_filter_replicate(image, x_radius, y_radius);
    }

    let kernel_width = (2 * x_radius + 1) as i64;
    let kernel_height = (2 * y_radius + 1) as i64;

    // Horizontal pass: integer mean over the extended window.
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0u32;
            for dx in 0..kernel_width {
                let Some(px) = border_coord(x as i64 + dx - x_radius as i64, width as i64, &border)
                else {
                    // Constant border: out-of-bounds samples count as zero.
                    continue;
                };
                sum += unsafe { image.unsafe_get_pixel(px as u32, y) }[0] as u32;
            }
            unsafe {
                debug_assert!(out.in_bounds(x, y));
                out.unsafe_put_pixel(x, y, Luma([(sum / kernel_width as u32) as u8]));
            }
        }
    }

    // Vertical pass: integer mean over the extended window of the horizontal
    // pass output. Write into a separate buffer so reads never see values
    // overwritten earlier in this pass.
    let mut vertical = Image::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0u32;
            for dy in 0..kernel_height {
                let Some(py) =
                    border_coord(y as i64 + dy - y_radius as i64, height as i64, &border)
                else {
                    continue;
                };
                sum += unsafe { out.unsafe_get_pixel(x, py as u32) }[0] as u32;
            }
            unsafe {
                debug_assert!(vertical.in_bounds(x, y));
                vertical.unsafe_put_pixel(x, y, Luma([(sum / kernel_height as u32) as u8]));
            }
        }
    }

    vertical
}

fn box_filter_replicate(image: &GrayImage, x_radius: u32, y_radius: u32) -> Image<Luma<u8>> {
    let (width, height) = image.dimensions();
    let mut out = Image::new(width, height);
    if width == 0 || height == 0 {
        return out;
    }

    let kernel_width = 2 * x_radius + 1;
    let kernel_height = 2 * y_radius + 1;

    let mut row_buffer = vec![0; (width + 2 * x_radius) as usize];
    for y in 0..height {
        row_running_sum(image, y, &mut row_buffer, x_radius);
        let val = row_buffer[(2 * x_radius) as usize] / kernel_width;
        unsafe {
            debug_assert!(out.in_bounds(0, y));
            out.unsafe_put_pixel(0, y, Luma([val as u8]));
        }
        for x in 1..width {
            // TODO: This way we pay rounding errors for each of the
            // TODO: x and y convolutions. Is there a better way?
            let u = (x + 2 * x_radius) as usize;
            let l = (x - 1) as usize;
            let val = (row_buffer[u] - row_buffer[l]) / kernel_width;
            unsafe {
                debug_assert!(out.in_bounds(x, y));
                out.unsafe_put_pixel(x, y, Luma([val as u8]));
            }
        }
    }

    let mut col_buffer = vec![0; (height + 2 * y_radius) as usize];
    for x in 0..width {
        column_running_sum(&out, x, &mut col_buffer, y_radius);
        let val = col_buffer[(2 * y_radius) as usize] / kernel_height;
        unsafe {
            debug_assert!(out.in_bounds(x, 0));
            out.unsafe_put_pixel(x, 0, Luma([val as u8]));
        }
        for y in 1..height {
            let u = (y + 2 * y_radius) as usize;
            let l = (y - 1) as usize;
            let val = (col_buffer[u] - col_buffer[l]) / kernel_height;
            unsafe {
                debug_assert!(out.in_bounds(x, y));
                out.unsafe_put_pixel(x, y, Luma([val as u8]));
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::GrayImage;

    #[test]
    fn test_box_filter_handles_empty_images() {
        let _ = box_filter(&GrayImage::new(0, 0), 3, 3);
        let _ = box_filter(&GrayImage::new(1, 0), 3, 3);
        let _ = box_filter(&GrayImage::new(0, 1), 3, 3);
    }

    #[test]
    fn test_box_filter() {
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6;
            7, 8, 9);

        // For this image we get the same answer from the two 1d
        // convolutions as from doing the 2d convolution in one step
        // (but we needn't in general, as in the former case we're
        // clipping to an integer value twice).
        let expected = gray_image!(
            2, 3, 3;
            4, 5, 5;
            6, 7, 7);

        assert_pixels_eq!(box_filter(&image, 1, 1), expected);
    }

    #[test]
    fn test_box_filter_border_modes_match_hand_computed_reference() {
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6;
            7, 8, 9);

        // Each output is the integer mean of the 3x3 window extended
        // according to the border policy, truncated once per pass as in
        // `box_filter`. Radius 1 on a 3-wide image makes reflect and
        // replicate coincide.
        let expected_replicate = gray_image!(
            2, 3, 3;
            4, 5, 5;
            6, 7, 7);
        // Wrap: every horizontal window sums the whole row (sum 15 -> 5),
        // then every vertical window sums three such rows (sum 15 -> 5) except
        // for the second truncation: the horizontal pass yields all 5s, whose
        // mean is 5, so every output is 5.
        let expected_wrap = gray_image!(
            5, 5, 5;
            5, 5, 5;
            5, 5, 5);
        // Constant zero: only the in-bounds samples contribute, divided by
        // the full kernel area (9) in each pass. At the corner the horizontal
        // pass yields (1 + 2) / 3 = 1, then the vertical pass yields
        // (1 + 3) / 3 = 1.
        let expected_constant = gray_image!(
            1, 2, 1;
            3, 5, 3;
            2, 4, 2);

        assert_pixels_eq!(
            box_filter_with_border(&image, 1, 1, Border::Replicate),
            expected_replicate
        );
        assert_pixels_eq!(
            box_filter_with_border(&image, 1, 1, Border::Reflect),
            expected_replicate
        );
        assert_pixels_eq!(
            box_filter_with_border(&image, 1, 1, Border::Wrap),
            expected_wrap
        );
        assert_pixels_eq!(
            box_filter_with_border(&image, 1, 1, Border::Constant(Luma([0u8]))),
            expected_constant
        );

        // Default function keeps its historical output exactly.
        assert_pixels_eq!(
            box_filter(&image, 1, 1),
            box_filter_with_border(&image, 1, 1, Border::Replicate)
        );
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod proptests {
    use super::*;
    use crate::proptest_utils::arbitrary_image;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn proptest_box_filter(
            img in arbitrary_image::<Luma<u8>>(0..200, 0..200),
            x_radius in 0..100u32,
            y_radius in 0..100u32,
        ) {
            let out = box_filter(&img, x_radius, y_radius);
            prop_assert_eq!(out.dimensions(), img.dimensions());
        }

        #[test]
        fn proptest_box_filter_default_matches_replicate(
            img in arbitrary_image::<Luma<u8>>(1..50, 1..50),
            x_radius in 0..10u32,
            y_radius in 0..10u32,
        ) {
            prop_assert_eq!(
                box_filter(&img, x_radius, y_radius),
                box_filter_with_border(&img, x_radius, y_radius, Border::Replicate),
            );
        }
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod benches {
    use super::*;
    use crate::utils::gray_bench_image;
    use test::{Bencher, black_box};

    #[bench]
    fn bench_box_filter(b: &mut Bencher) {
        let image = gray_bench_image(500, 500);
        b.iter(|| {
            let filtered = box_filter(&image, 7, 7);
            black_box(filtered);
        });
    }
}
