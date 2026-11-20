//! Trait definitions and type aliases.

use crate::geometric_transformations::Border;
use image::{ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};

/// An `ImageBuffer` containing Pixels of type P with storage `Vec<P::Subpixel>`.
/// Most operations in this library only support inputs of type `Image`, rather
/// than arbitrary `image::GenericImage`s. This is obviously less flexible, but
/// has the advantage of allowing many functions to be more performant. We may want
/// to add more flexibility later, but this should not be at the expense of performance.
/// When specialisation lands we should be able to do this by defining traits for images
/// with contiguous storage.
pub type Image<P> = ImageBuffer<P, Vec<<P as Pixel>::Subpixel>>;

/// Image containers that can sample outside of their boundaries.
pub(crate) trait BoundaryAccess<P: Pixel> {
    /// Returns the pixel or falls back to the implementation defined by [`Border`].
    fn get_pixel_or_extend(&self, x: i64, y: i64, extend: Border<P>) -> P;
}
impl<P: Pixel> BoundaryAccess<P> for Image<P> {
    fn get_pixel_or_extend(&self, x: i64, y: i64, extend: Border<P>) -> P {
        let (w, h) = self.dimensions();
        let (x, y) = match border_coords(x, y, w as i64, h as i64, &extend) {
            Some((x, y)) => (x, y),
            None => match extend {
                Border::Constant(default) => return default,
                // `border_coords` only returns `None` for a constant border.
                _ => unreachable!(),
            },
        };
        *self.get_pixel(x as u32, y as u32)
    }
}

/// Maps a single coordinate to an in-bounds coordinate according to `border`.
///
/// Returns `None` for a [`Border::Constant`] border when `coord` is outside of
/// `0..len`.
pub(crate) fn border_coord<P: Pixel>(coord: i64, len: i64, border: &Border<P>) -> Option<i64> {
    if (0..len).contains(&coord) {
        return Some(coord);
    }
    match border {
        Border::Constant(_) => None,
        Border::Replicate => Some(coord.clamp(0, len - 1)),
        Border::Wrap => Some(coord.rem_euclid(len)),
        Border::Reflect => {
            // Mirror about the edge without repeating the edge pixel, e.g. for
            // a side of length 5 the extended coordinates are
            // `..., 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, ...`.
            let period = 2 * len;
            let c = coord.rem_euclid(period);
            Some(if c < len { c } else { period - c - 1 })
        }
    }
}

/// Maps a 2d coordinate to an in-bounds coordinate according to `border`.
///
/// Returns `None` for a [`Border::Constant`] border when either coordinate is
/// outside of the image.
pub(crate) fn border_coords<P: Pixel>(
    x: i64,
    y: i64,
    width: i64,
    height: i64,
    border: &Border<P>,
) -> Option<(i64, i64)> {
    Some((
        border_coord(x, width, border)?,
        border_coord(y, height, border)?,
    ))
}

/// Pixels which have a named Black value.
pub trait HasBlack {
    /// Returns a black pixel of this type.
    fn black() -> Self;
}

/// Pixels which have a named White value.
pub trait HasWhite {
    /// Returns a white pixel of this type.
    fn white() -> Self;
}

macro_rules! impl_black_white {
    ($for_:ty, $min:expr, $max:expr) => {
        impl HasBlack for $for_ {
            fn black() -> Self {
                $min
            }
        }

        impl HasWhite for $for_ {
            fn white() -> Self {
                $max
            }
        }
    };
}

impl_black_white!(Luma<u8>, Luma([u8::MIN]), Luma([u8::MAX]));
impl_black_white!(Luma<u16>, Luma([u16::MIN]), Luma([u16::MAX]));
impl_black_white!(
    LumaA<u8>,
    LumaA([u8::MIN, u8::MAX]),
    LumaA([u8::MAX, u8::MAX])
);
impl_black_white!(
    LumaA<u16>,
    LumaA([u16::MIN, u16::MAX]),
    LumaA([u16::MAX, u16::MAX])
);
impl_black_white!(Rgb<u8>, Rgb([u8::MIN; 3]), Rgb([u8::MAX; 3]));
impl_black_white!(Rgb<u16>, Rgb([u16::MIN; 3]), Rgb([u16::MAX; 3]));
impl_black_white!(
    Rgba<u8>,
    Rgba([u8::MIN, u8::MIN, u8::MIN, u8::MAX]),
    Rgba([u8::MAX, u8::MAX, u8::MAX, u8::MAX])
);
impl_black_white!(
    Rgba<u16>,
    Rgba([u16::MIN, u16::MIN, u16::MIN, u16::MAX]),
    Rgba([u16::MAX, u16::MAX, u16::MAX, u16::MAX])
);

/// Something with a 2d position.
pub trait Position {
    /// x-coordinate.
    fn x(&self) -> u32;
    /// y-coordinate.
    fn y(&self) -> u32;
}

/// Something with a score.
pub trait Score {
    /// Score of this item.
    fn score(&self) -> f32;
}

/// A type to which we can clamp a value of type T.
/// Implementations are not required to handle `NaN`s gracefully.
pub trait Clamp<T> {
    /// Clamp `x` to a valid value for this type.
    fn clamp(x: T) -> Self;
}

/// Creates an implementation of Clamp<From> for type To.
macro_rules! implement_clamp {
    ($from:ty, $to:ty, $min:expr, $max:expr, $min_from:expr, $max_from:expr) => {
        impl Clamp<$from> for $to {
            fn clamp(x: $from) -> $to {
                if x < $max_from as $from {
                    if x > $min_from as $from {
                        x as $to
                    } else {
                        $min
                    }
                } else {
                    $max
                }
            }
        }
    };
}

/// Implements Clamp<T> for T, for all input types T.
macro_rules! implement_identity_clamp {
    ( $($t:ty),* ) => {
        $(
            impl Clamp<$t> for $t {
                fn clamp(x: $t) -> $t { x }
            }
        )*
    };
}

implement_clamp!(i16, u8, u8::MIN, u8::MAX, u8::MIN as i16, u8::MAX as i16);
implement_clamp!(u16, u8, u8::MIN, u8::MAX, u8::MIN as u16, u8::MAX as u16);
implement_clamp!(i32, u8, u8::MIN, u8::MAX, u8::MIN as i32, u8::MAX as i32);
implement_clamp!(u32, u8, u8::MIN, u8::MAX, u8::MIN as u32, u8::MAX as u32);
implement_clamp!(f32, u8, u8::MIN, u8::MAX, u8::MIN as f32, u8::MAX as f32);
implement_clamp!(f64, u8, u8::MIN, u8::MAX, u8::MIN as f64, u8::MAX as f64);

implement_clamp!(
    i32,
    u16,
    u16::MIN,
    u16::MAX,
    u16::MIN as i32,
    u16::MAX as i32
);
implement_clamp!(
    f32,
    u16,
    u16::MIN,
    u16::MAX,
    u16::MIN as f32,
    u16::MAX as f32
);
implement_clamp!(
    f64,
    u16,
    u16::MIN,
    u16::MAX,
    u16::MIN as f64,
    u16::MAX as f64
);

implement_clamp!(
    i32,
    i16,
    i16::MIN,
    i16::MAX,
    i16::MIN as i32,
    i16::MAX as i32
);

implement_identity_clamp!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

#[cfg(test)]
mod tests {
    use super::{Clamp, border_coord};
    use crate::geometric_transformations::Border;
    use image::Luma;

    #[test]
    fn test_border_coord_replicate() {
        let b: Border<Luma<u8>> = Border::Replicate;
        // Coordinates in bounds are unchanged.
        assert_eq!(border_coord(0, 4, &b), Some(0));
        assert_eq!(border_coord(3, 4, &b), Some(3));
        // Coordinates out of bounds clamp to the nearest edge.
        assert_eq!(border_coord(-1, 4, &b), Some(0));
        assert_eq!(border_coord(-7, 4, &b), Some(0));
        assert_eq!(border_coord(4, 4, &b), Some(3));
        assert_eq!(border_coord(10, 4, &b), Some(3));
    }

    #[test]
    fn test_border_coord_wrap() {
        let b: Border<Luma<u8>> = Border::Wrap;
        assert_eq!(border_coord(0, 4, &b), Some(0));
        assert_eq!(border_coord(3, 4, &b), Some(3));
        assert_eq!(border_coord(4, 4, &b), Some(0));
        assert_eq!(border_coord(6, 4, &b), Some(2));
        assert_eq!(border_coord(-1, 4, &b), Some(3));
        assert_eq!(border_coord(-5, 4, &b), Some(3));
        assert_eq!(border_coord(-6, 4, &b), Some(2));
    }

    #[test]
    fn test_border_coord_reflect() {
        let b: Border<Luma<u8>> = Border::Reflect;
        // For a side of length 4 the periodic extension is
        // ..., 1, 0, 0, 1, 2, 3, 3, 2, 1, 0, 0, 1, ...
        assert_eq!(border_coord(0, 4, &b), Some(0));
        assert_eq!(border_coord(3, 4, &b), Some(3));
        assert_eq!(border_coord(4, 4, &b), Some(3));
        assert_eq!(border_coord(5, 4, &b), Some(2));
        assert_eq!(border_coord(6, 4, &b), Some(1));
        assert_eq!(border_coord(7, 4, &b), Some(0));
        assert_eq!(border_coord(8, 4, &b), Some(0));
        assert_eq!(border_coord(-1, 4, &b), Some(0));
        assert_eq!(border_coord(-2, 4, &b), Some(1));
        assert_eq!(border_coord(-3, 4, &b), Some(2));
        assert_eq!(border_coord(-4, 4, &b), Some(3));
        assert_eq!(border_coord(-5, 4, &b), Some(3));
        assert_eq!(border_coord(-6, 4, &b), Some(2));
        assert_eq!(border_coord(-7, 4, &b), Some(1));
        assert_eq!(border_coord(-8, 4, &b), Some(0));
    }

    #[test]
    fn test_border_coord_constant() {
        let b: Border<Luma<u8>> = Border::Constant(Luma([9u8]));
        assert_eq!(border_coord(0, 4, &b), Some(0));
        assert_eq!(border_coord(3, 4, &b), Some(3));
        assert_eq!(border_coord(-1, 4, &b), None);
        assert_eq!(border_coord(4, 4, &b), None);
    }

    #[test]
    fn test_clamp_f32_u8() {
        let t: u8 = Clamp::clamp(255f32);
        assert_eq!(t, 255u8);
        let u: u8 = Clamp::clamp(300f32);
        assert_eq!(u, 255u8);
        let v: u8 = Clamp::clamp(0f32);
        assert_eq!(v, 0u8);
        let w: u8 = Clamp::clamp(-5f32);
        assert_eq!(w, 0u8);
    }

    #[test]
    fn test_clamp_f32_u16() {
        let t: u16 = Clamp::clamp(65535f32);
        assert_eq!(t, 65535u16);
        let u: u16 = Clamp::clamp(300000f32);
        assert_eq!(u, 65535u16);
        let v: u16 = Clamp::clamp(0f32);
        assert_eq!(v, 0u16);
        let w: u16 = Clamp::clamp(-5f32);
        assert_eq!(w, 0u16);
    }
}
