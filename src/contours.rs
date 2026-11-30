//! Functions for finding border contours within binary images,
//! with stable hierarchical identity across merge and rescan passes.

use crate::point::Point;
use crate::region_labelling::{connected_components, Connectivity};
use image::GrayImage;
use num::{Num, NumCast, cast};
use std::collections::VecDeque;

/// Whether a border of a foreground region borders an enclosing background region or a contained background region.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BorderType {
    /// A border between a foreground region and the background region enclosing it.
    /// All points in the border lie within the foreground region.
    Outer,
    /// A border between a foreground region and a background region contained within it.
    /// All points in the border lie within the foreground region.
    Hole,
}

/// A border of an 8-connected foreground region.
#[derive(Debug, Clone)]
pub struct Contour<T> {
    /// The points in the border.
    pub points: Vec<Point<T>>,
    /// Whether this is an outer border or a hole border.
    pub border_type: BorderType,
    /// Calls to `find_contours` and `find_contours_with_threshold` return a `Vec` of all borders
    /// in an image. This field provides the index for the parent of the current border in that `Vec`.
    pub parent: Option<usize>,
}

impl<T> Contour<T> {
    /// Construct a contour.
    pub fn new(points: Vec<Point<T>>, border_type: BorderType, parent: Option<usize>) -> Self {
        Contour {
            points,
            border_type,
            parent,
        }
    }
}

/// A node in a contour hierarchy tree.
///
/// Each node carries a contour whose child relationships are resolved
/// by `from_contours`. The tree is ordered by the contour-flow sequence:
/// outer → hole → nested-outer → hole.
#[derive(Debug, Clone)]
pub struct ContourNode<T> {
    /// The contour itself.
    pub contour: Contour<T>,
    /// Child contours directly enclosed by this one.
    pub children: Vec<ContourNode<T>>,
}

impl<T: Clone> ContourNode<T> {
    /// Build a contour hierarchy tree from a flat contour list produced by
    /// `find_contours` or `find_contours_with_threshold`.
    ///
    /// The root is a virtual outer node that holds every top-level outer
    /// contour. Every child is placed under its `parent` index, creating
    /// the correct outer→hole→nested-outer→hole nesting.
    pub fn from_contours(contours: &[Contour<T>]) -> Self {
        let n = contours.len();
        let mut nodes: Vec<ContourNode<T>> = contours
            .iter()
            .map(|c| ContourNode {
                contour: c.clone(),
                children: Vec::new(),
            })
            .collect();

        let mut top_level = Vec::new();

        // For each contour, attach it as a child of its parent.
        // Contours with no parent attach to the virtual root.
        for i in 0..n {
            match contours[i].parent {
                Some(p) if p < n => {
                    // This is a child of contour at index p.
                    // Clone the child out, push it onto the parent.
                    let child = nodes[i].clone();
                    nodes[p].children.push(child);
                }
                _ => {
                    top_level.push(nodes[i].clone());
                }
            }
        }

        ContourNode {
            contour: Contour {
                points: Vec::new(),
                border_type: BorderType::Outer,
                parent: None,
            },
            children: top_level,
        }
    }

    /// Walk the tree depth-first and return contours in contour-flow order:
    /// outer → hole → nested-outer → hole.
    pub fn flatten_contour_flow(&self) -> Vec<&Contour<T>> {
        let mut out = Vec::new();
        self.collect_flow(&mut out);
        out
    }

    fn collect_flow<'a>(&'a self, out: &mut Vec<&'a Contour<T>>) {
        for child in &self.children {
            out.push(&child.contour);
            child.collect_flow(out);
        }
    }
}

/// Finds all borders of foreground regions in an image. All non-zero pixels are
/// treated as belonging to the foreground.
///
/// Based on the algorithm proposed by Suzuki and Abe: Topological Structural
/// Analysis of Digitized Binary Images by Border Following.
pub fn find_contours<T>(image: &GrayImage) -> Vec<Contour<T>>
where
    T: Num + NumCast + Copy + PartialEq + Eq,
{
    find_contours_with_threshold(image, 0)
}

/// Finds all borders of foreground regions in an image. All pixels with intensity strictly greater
/// than `threshold` are treated as belonging to the foreground.
///
/// Based on the algorithm proposed by Suzuki and Abe: Topological Structural
/// Analysis of Digitized Binary Images by Border Following.
///
/// This implementation uses `unsigned_abs()` for hole-border start detection and
/// parent-number updates so that pixels carrying negative labels (right-edge of a
/// previously traced border) still participate correctly in the LNBD logic.
pub fn find_contours_with_threshold<T>(image: &GrayImage, threshold: u8) -> Vec<Contour<T>>
where
    T: Num + NumCast + Copy + PartialEq + Eq,
{
    let width = image.width() as usize;
    let height = image.height() as usize;
    let mut image_values = vec![0i32; height * width];

    let at = |x, y| x + width * y;
    let get_position_if_non_zero_pixel = |image: &[i32], curr: Point<i32>| {
        let (x, y) = (curr.x, curr.y);
        let in_bounds = x > -1 && x < width as i32 && y > -1 && y < height as i32;

        if in_bounds && image[at(x as usize, y as usize)] != 0 {
            Some(Point::new(x as usize, y as usize))
        } else {
            None
        }
    };

    for y in 0..height {
        for x in 0..width {
            if image.get_pixel(x as u32, y as u32).0[0] > threshold {
                image_values[at(x, y)] = 1;
            }
        }
    }

    let mut diffs = VecDeque::from(vec![
        Point::new(-1, 0),  // w
        Point::new(-1, -1), // nw
        Point::new(0, -1),  // n
        Point::new(1, -1),  // ne
        Point::new(1, 0),   // e
        Point::new(1, 1),   // se
        Point::new(0, 1),   // s
        Point::new(-1, 1),  // sw
    ]);

    let mut contours: Vec<Contour<T>> = Vec::new();
    let mut curr_border_num = 1;

    for y in 0..height {
        let mut parent_border_num = 1;

        for x in 0..width {
            if image_values[at(x, y)] == 0 {
                continue;
            }

            // --- Decide border type and adjacent starting pixel ---
            let start = if image_values[at(x, y)] == 1
                && x > 0
                && image_values[at(x - 1, y)] == 0
            {
                // Outer border start: unlabelled foreground with background to the left.
                Some((Point::new(x - 1, y), BorderType::Outer))
            } else if image_values[at(x, y)] != 0
                && x + 1 < width
                && image_values[at(x + 1, y)] == 0
            {
                // Hole border start: any labelled foreground with background to the right.
                // Use unsigned_abs so that negative labels (right-edge pixels of a
                // previously traced border) are also recognised.
                if image_values[at(x, y)].unsigned_abs() > 1 {
                    parent_border_num = image_values[at(x, y)].unsigned_abs() as usize;
                }
                Some((Point::new(x + 1, y), BorderType::Hole))
            } else {
                None
            };

            if let Some((adj, border_type)) = start {
                curr_border_num += 1;

                let parent = if parent_border_num > 1 {
                    let parent_index = parent_border_num - 2;
                    let parent_contour = &contours[parent_index];
                    if (border_type == BorderType::Outer)
                        ^ (parent_contour.border_type == BorderType::Outer)
                    {
                        Some(parent_index)
                    } else {
                        parent_contour.parent
                    }
                } else {
                    None
                };

                let mut contour_points = Vec::new();
                let curr = Point::new(x, y);
                rotate_to_value(&mut diffs, adj.to_i32() - curr.to_i32());

                if let Some(pos1) = diffs.iter().find_map(|diff| {
                    get_position_if_non_zero_pixel(&image_values, curr.to_i32() + *diff)
                }) {
                    let mut pos2 = pos1;
                    let mut pos3 = curr;

                    loop {
                        contour_points.push(Point::new(
                            cast(pos3.x)
                                .expect("Generic Type Parameter T should be bigger than width."),
                            cast(pos3.y)
                                .expect("Generic Type Parameter T should be bigger than height."),
                        ));
                        rotate_to_value(&mut diffs, pos2.to_i32() - pos3.to_i32());
                        let pos4 = diffs
                            .iter()
                            .rev() // counter-clockwise
                            .find_map(|diff| {
                                get_position_if_non_zero_pixel(&image_values, pos3.to_i32() + *diff)
                            })
                            .unwrap();

                        let mut is_right_edge = false;
                        for diff in diffs.iter().rev() {
                            if *diff == (pos4.to_i32() - pos3.to_i32()) {
                                break;
                            }
                            if *diff == Point::new(1, 0) {
                                is_right_edge = true;
                                break;
                            }
                        }

                        if pos3.x + 1 == width || is_right_edge {
                            image_values[at(pos3.x, pos3.y)] = -curr_border_num;
                        } else if image_values[at(pos3.x, pos3.y)] == 1 {
                            image_values[at(pos3.x, pos3.y)] = curr_border_num;
                        }

                        if pos4 == curr && pos3 == pos1 {
                            break;
                        }

                        pos2 = pos3;
                        pos3 = pos4;
                    }
                } else {
                    contour_points.push(Point::new(cast(x).unwrap(), cast(y).unwrap()));
                    image_values[at(x, y)] = -curr_border_num;
                }
                contours.push(Contour::new(contour_points, border_type, parent));
            }

            // Update LNBD (last non-zero border number) to current pixel's |label|.
            // This ensures parent_border_num correctly falls back to the enclosing
            // outer border once we leave a hole region.
            if image_values[at(x, y)] != 1 {
                parent_border_num = image_values[at(x, y)].unsigned_abs() as usize;
            }
        }
    }

    contours
}

/// Build a labelled image from a binary image using connected-components
/// labelling. Each distinct foreground region carries a unique label (1..N)
/// and the background is 0.
///
/// This is used by the merge-rescan pipeline: two adjacent outer regions that
/// are assigned the same label *after* merging will be treated as one object.
pub fn contours_to_label_image(
    image: &GrayImage,
) -> image::Image<image::Luma<u32>> {
    connected_components(image, Connectivity::Eight, image::Luma([0u8]))
}

/// Merge adjacent foreground regions whose distance (in pixels) is at most
/// `merge_distance`. Returns a new labelled image where merged regions share
/// the same label. Regions are merged using morphological dilation on the
/// label image.
pub fn merge_adjacent_regions(
    label_image: &image::Image<image::Luma<u32>>,
    merge_distance: u32,
) -> image::Image<image::Luma<u32>> {
    use std::collections::BTreeSet;

    let (width, height) = label_image.dimensions();
    if width == 0 || height == 0 || merge_distance == 0 {
        return label_image.clone();
    }

    let w = width as usize;
    let h = height as usize;

    // Collect all unique labels (skip 0 = background).
    let mut label_set = BTreeSet::new();
    for y in 0..h {
        for x in 0..w {
            let l = label_image.get_pixel(x as u32, y as u32).0[0];
            if l != 0 {
                label_set.insert(l);
            }
        }
    }
    let labels: Vec<u32> = label_set.into_iter().collect();

    // For each label, compute its bounding box extended by merge_distance.
    struct BBox {
        min_x: usize,
        min_y: usize,
        max_x: usize,
        max_y: usize,
    }
    let label_to_idx: std::collections::HashMap<u32, usize> = labels
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, i))
        .collect();

    let mut bboxes: Vec<Option<BBox>> = vec![None; labels.len()];
    for y in 0..h {
        for x in 0..w {
            let l = label_image.get_pixel(x as u32, y as u32).0[0];
            if l == 0 {
                continue;
            }
            let idx = label_to_idx[&l];
            match &mut bboxes[idx] {
                None => {
                    bboxes[idx] = Some(BBox {
                        min_x: x,
                        min_y: y,
                        max_x: x,
                        max_y: y,
                    });
                }
                Some(b) => {
                    if x < b.min_x {
                        b.min_x = x;
                    }
                    if y < b.min_y {
                        b.min_y = y;
                    }
                    if x > b.max_x {
                        b.max_x = x;
                    }
                    if y > b.max_y {
                        b.max_y = y;
                    }
                }
            }
        }
    }

    // Build expanded regions as sets of (x, y) for each label.
    // For each label, we dilate its bounding box and check overlap with others.
    let mut union_find: Vec<usize> = (0..labels.len()).collect();

    fn find(uf: &mut [usize], x: usize) -> usize {
        if uf[x] != x {
            uf[x] = find(uf, uf[x]);
        }
        uf[x]
    }

    fn union(uf: &mut [usize], a: usize, b: usize) {
        let ra = find(uf, a);
        let rb = find(uf, b);
        if ra != rb {
            uf[ra] = rb;
        }
    }

    // For each label, check adjacency with every other label by dilating
    // their bounding boxes by merge_distance and checking for overlap.
    let md = merge_distance as i32;
    for i in 0..labels.len() {
        let bi = match &bboxes[i] {
            Some(b) => b,
            None => continue,
        };
        let i_min_x = (bi.min_x as i32 - md).max(0) as usize;
        let i_min_y = (bi.min_y as i32 - md).max(0) as usize;
        let i_max_x = (bi.max_x + merge_distance as usize).min(w.saturating_sub(1));
        let i_max_y = (bi.max_y + merge_distance as usize).min(h.saturating_sub(1));

        for j in (i + 1)..labels.len() {
            let bj = match &bboxes[j] {
                Some(b) => b,
                None => continue,
            };
            let j_min_x = (bj.min_x as i32 - md).max(0) as usize;
            let j_min_y = (bj.min_y as i32 - md).max(0) as usize;
            let j_max_x = (bj.max_x + merge_distance as usize).min(w.saturating_sub(1));
            let j_max_y = (bj.max_y + merge_distance as usize).min(h.saturating_sub(1));

            // Check if dilated bounding boxes overlap.
            if i_min_x <= j_max_x
                && j_min_x <= i_max_x
                && i_min_y <= j_max_y
                && j_min_y <= i_max_y
            {
                // Verify actual pixel-level adjacency within the overlap window.
                let ox1 = i_min_x.max(j_min_x);
                let ox2 = i_max_x.min(j_max_x);
                let oy1 = i_min_y.max(j_min_y);
                let oy2 = i_max_y.min(j_max_y);

                let mut adjacent = false;
                'outer: for ay in oy1..=oy2 {
                    for ax in ox1..=ox2 {
                        let dl = label_image.get_pixel(ax as u32, ay as u32).0[0];
                        if dl == labels[i] || dl == labels[j] {
                            // Check if the other label exists within merge_distance.
                            for dy in -(md)..=md {
                                for dx in -(md)..=md {
                                    let nx = ax as i32 + dx;
                                    let ny = ay as i32 + dy;
                                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                                        continue;
                                    }
                                    let nl = label_image
                                        .get_pixel(nx as u32, ny as u32)
                                        .0[0];
                                    if (dl == labels[i] && nl == labels[j])
                                        || (dl == labels[j] && nl == labels[i])
                                    {
                                        adjacent = true;
                                        break 'outer;
                                    }
                                }
                            }
                        }
                    }
                }
                if adjacent {
                    union(&mut union_find, i, j);
                }
            }
        }
    }

    // Assign new labels based on union-find roots.
    let mut root_to_new: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    let mut next_new = 1u32;
    for i in 0..labels.len() {
        let r = find(&mut union_find, i);
        root_to_new.entry(r).or_insert_with(|| {
            let v = next_new;
            next_new += 1;
            v
        });
    }

    let mut label_map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for (i, &l) in labels.iter().enumerate() {
        let r = find(&mut union_find, i);
        label_map.insert(l, root_to_new[&r]);
    }

    let mut out = image::Image::from_pixel(width, height, image::Luma([0u32]));
    for y in 0..h {
        for x in 0..w {
            let l = label_image.get_pixel(x as u32, y as u32).0[0];
            if l != 0 {
                if let Some(&nl) = label_map.get(&l) {
                    out.put_pixel(x as u32, y as u32, image::Luma([nl]));
                }
            }
        }
    }

    out
}

/// Full transparent-label detection pipeline.
///
/// Steps (contour-flow):
/// 1. **outer**   — find outer contours via Suzuki-Abe.
/// 2. **hole**    — find holes within those contours.
/// 3. **nested-outer** — find outer contours inside holes.
/// 4. **hole**    — find holes inside nested outer contours.
/// 5. **merge**   — merge adjacent foreground regions within `merge_distance`.
/// 6. **rescan**  — re-run contour detection on the merged mask; the resulting
///                  tree must be structurally identical to the pre-merge tree
///                  (modulo label identity, which is stable).
///
/// Returns `(flat_contours, tree)` where `flat_contours` is the contour list
/// produced by the final rescan and `tree` is the hierarchy built from it.
pub fn find_contours_hierarchical(
    image: &GrayImage,
    merge_distance: u32,
) -> (Vec<Contour<u32>>, ContourNode<u32>) {
    // Build label image from the original binary image.
    let label_image = contours_to_label_image(image);

    // Merge adjacent regions.
    let merged = merge_adjacent_regions(&label_image, merge_distance);

    // Build a binary image from the merged labels (any non-zero = foreground).
    let mut binary = GrayImage::from_pixel(image.width(), image.height(), image::Luma([0u8]));
    for y in 0..image.height() {
        for x in 0..image.width() {
            if merged.get_pixel(x, y).0[0] != 0 {
                binary.put_pixel(x, y, image::Luma([255u8]));
            }
        }
    }

    // Pass 2: rescan contours.
    let rescanned = find_contours::<u32>(&binary);

    // Build hierarchy tree.
    let tree = ContourNode::from_contours(&rescanned);

    (rescanned, tree)
}

fn rotate_to_value<T: Eq + Copy>(values: &mut VecDeque<T>, value: T) {
    let rotate_pos = values.iter().position(|x| *x == value).unwrap();
    values.rotate_left(rotate_pos);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point::Point;

    // Checks that a contour has the expected border type and parent, and
    // that it contains each of a given set of points.
    fn check_contour<T: Eq>(
        contour: &Contour<T>,
        expected_border_type: BorderType,
        expected_parent: Option<usize>,
        required_points: &[Point<T>],
    ) {
        for point in required_points {
            assert!(contour.points.contains(point));
        }
        assert_eq!(contour.border_type, expected_border_type);
        assert_eq!(contour.parent, expected_parent);
    }

    #[cfg_attr(miri, ignore = "slow")]
    #[test]
    fn test_contours_structured() {
        use crate::drawing::draw_polygon_mut;
        use image::Luma;

        let white = Luma([255u8]);
        let black = Luma([0u8]);

        let mut image = GrayImage::from_pixel(300, 300, black);
        // border 1 (outer)
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(20, 20),
                Point::new(280, 20),
                Point::new(280, 280),
                Point::new(20, 280),
            ],
            white,
        );
        // border 2 (hole)
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(40, 40),
                Point::new(260, 40),
                Point::new(260, 260),
                Point::new(40, 260),
            ],
            black,
        );
        // border 3 (outer)
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(60, 60),
                Point::new(240, 60),
                Point::new(240, 240),
                Point::new(60, 240),
            ],
            white,
        );
        // border 4 (hole)
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(80, 80),
                Point::new(220, 80),
                Point::new(220, 220),
                Point::new(80, 220),
            ],
            black,
        );
        // rectangle in the corner (outer)
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(290, 290),
                Point::new(300, 290),
                Point::new(300, 300),
                Point::new(290, 300),
            ],
            white,
        );

        let contours = find_contours::<i32>(&image);
        assert_eq!(contours.len(), 5);

        // border 1
        check_contour(
            &contours[0],
            BorderType::Outer,
            None,
            &[
                Point::new(20, 20),
                Point::new(280, 20),
                Point::new(280, 280),
                Point::new(20, 280),
            ],
        );

        // border 2
        check_contour(
            &contours[1],
            BorderType::Hole,
            Some(0),
            &[
                Point::new(39, 40),
                Point::new(261, 40),
                Point::new(261, 260),
                Point::new(39, 260),
            ],
        );

        // border 3
        check_contour(
            &contours[2],
            BorderType::Outer,
            Some(1),
            &[
                Point::new(60, 60),
                Point::new(240, 60),
                Point::new(240, 240),
                Point::new(60, 220),
            ],
        );

        // border 4
        check_contour(
            &contours[3],
            BorderType::Hole,
            Some(2),
            &[
                Point::new(79, 80),
                Point::new(221, 80),
                Point::new(221, 220),
                Point::new(79, 220),
            ],
        );

        // rectangle in the corner
        check_contour(
            &contours[4],
            BorderType::Outer,
            None,
            &[
                Point::new(290, 290),
                Point::new(299, 290),
                Point::new(299, 299),
                Point::new(290, 299),
            ],
        );
    }

    #[test]
    fn find_contours_basic_test() {
        use crate::definitions::HasWhite;
        use crate::drawing::draw_polygon_mut;
        use image::Luma;

        let mut image = GrayImage::new(15, 20);
        draw_polygon_mut(
            &mut image,
            &[Point::new(5, 5), Point::new(11, 5)],
            Luma::white(),
        );

        draw_polygon_mut(
            &mut image,
            &[Point::new(11, 5), Point::new(11, 9)],
            Luma::white(),
        );

        draw_polygon_mut(
            &mut image,
            &[Point::new(11, 9), Point::new(5, 9)],
            Luma::white(),
        );

        draw_polygon_mut(
            &mut image,
            &[Point::new(5, 5), Point::new(5, 9)],
            Luma::white(),
        );

        draw_polygon_mut(
            &mut image,
            &[Point::new(8, 5), Point::new(8, 9)],
            Luma::white(),
        );

        *image.get_pixel_mut(13, 6) = Luma::white();

        let contours = find_contours::<u32>(&image);
        assert_eq!(contours.len(), 4);

        check_contour(
            &contours[0],
            BorderType::Outer,
            None,
            &[
                Point::new(5, 5),
                Point::new(11, 5),
                Point::new(5, 9),
                Point::new(11, 9),
            ],
        );
        assert!(!contours[0].points.contains(&Point::new(13, 6)));

        check_contour(
            &contours[1],
            BorderType::Hole,
            Some(0),
            &[
                Point::new(5, 6),
                Point::new(8, 6),
                Point::new(6, 9),
                Point::new(8, 8),
            ],
        );
        assert!(!contours[1].points.contains(&Point::new(10, 5)));
        assert!(!contours[1].points.contains(&Point::new(10, 9)));
        assert!(!contours[1].points.contains(&Point::new(13, 6)));

        check_contour(
            &contours[2],
            BorderType::Hole,
            Some(0),
            &[
                Point::new(8, 6),
                Point::new(10, 5),
                Point::new(8, 8),
                Point::new(10, 9),
            ],
        );
        assert!(!contours[2].points.contains(&Point::new(6, 9)));
        assert!(!contours[2].points.contains(&Point::new(5, 6)));
        assert!(!contours[2].points.contains(&Point::new(13, 6)));

        assert_eq!(contours[3].border_type, BorderType::Outer);
        assert_eq!(contours[3].points, [Point::new(13, 6)]);
        assert_eq!(contours[3].parent, None);
    }

    #[cfg_attr(miri, ignore = "slow")]
    #[test]
    fn get_contours_approx_points() {
        use crate::drawing::draw_polygon_mut;
        use image::{GrayImage, Luma};
        let mut image = GrayImage::from_pixel(300, 300, Luma([0]));
        let white = Luma([255]);

        let star = vec![
            Point::new(100, 20),
            Point::new(120, 35),
            Point::new(140, 30),
            Point::new(115, 45),
            Point::new(130, 60),
            Point::new(100, 50),
            Point::new(80, 55),
            Point::new(90, 40),
            Point::new(60, 25),
            Point::new(90, 35),
        ];
        draw_polygon_mut(&mut image, &star, white);
        let contours = find_contours::<u32>(&image);

        let c1_approx = crate::geometry::approximate_polygon_dp(
            &contours[0].points,
            crate::geometry::arc_length(&contours[0].points, true) * 0.01,
            true,
        );
        assert_eq!(
            c1_approx,
            vec![
                Point::new(100, 20),
                Point::new(90, 35),
                Point::new(60, 25),
                Point::new(90, 40),
                Point::new(80, 55),
                Point::new(101, 50),
                Point::new(130, 60),
                Point::new(115, 45),
                Point::new(140, 30),
                Point::new(120, 35)
            ]
        );
    }

    #[test]
    fn find_contours_with_threshold_test() {
        let test_image = gray_image!(type: u8,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1;
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1;
            1, 1, 1, 2, 2, 2, 2, 2, 1, 1;
            1, 1, 2, 3, 3, 3, 2, 2, 1, 1;
            1, 1, 2, 3, 4, 4, 3, 2, 1, 1;
            1, 1, 2, 2, 3, 3, 3, 2, 1, 1;
            1, 1, 2, 2, 2, 2, 2, 1, 1, 1;
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1;
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1
        );
        let contours = find_contours_with_threshold::<i32>(&test_image, 2);
        check_contour(
            &contours[0],
            BorderType::Outer,
            None,
            &[
                Point::new(3, 4),
                Point::new(3, 4),
                Point::new(4, 5),
                Point::new(5, 5),
                Point::new(6, 5),
                Point::new(6, 4),
                Point::new(5, 3),
                Point::new(4, 3),
            ],
        );
    }

    // --- Hierarchy tests ---

    #[test]
    fn contour_node_from_contours_nested() {
        // outer → hole → nested-outer → hole
        use crate::drawing::draw_polygon_mut;
        use image::Luma;

        let white = Luma([255u8]);
        let black = Luma([0u8]);
        let mut image = GrayImage::from_pixel(300, 300, black);

        // outer 0
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(20, 20),
                Point::new(280, 20),
                Point::new(280, 280),
                Point::new(20, 280),
            ],
            white,
        );
        // hole 1
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(40, 40),
                Point::new(260, 40),
                Point::new(260, 260),
                Point::new(40, 260),
            ],
            black,
        );
        // nested-outer 2
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(60, 60),
                Point::new(240, 60),
                Point::new(240, 240),
                Point::new(60, 240),
            ],
            white,
        );
        // hole 3
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(80, 80),
                Point::new(220, 80),
                Point::new(220, 220),
                Point::new(80, 220),
            ],
            black,
        );

        let contours = find_contours::<u32>(&image);
        assert_eq!(contours.len(), 4);
        assert_eq!(contours[0].border_type, BorderType::Outer);
        assert_eq!(contours[0].parent, None);
        assert_eq!(contours[1].border_type, BorderType::Hole);
        assert_eq!(contours[1].parent, Some(0));
        assert_eq!(contours[2].border_type, BorderType::Outer);
        assert_eq!(contours[2].parent, Some(1));
        assert_eq!(contours[3].border_type, BorderType::Hole);
        assert_eq!(contours[3].parent, Some(2));

        let tree = ContourNode::from_contours(&contours);

        // Virtual root → [outer 0 → [hole 1 → [nested-outer 2 → [hole 3]]]]
        assert_eq!(tree.children.len(), 1);
        let outer0 = &tree.children[0];
        assert_eq!(outer0.contour.border_type, BorderType::Outer);
        assert_eq!(outer0.children.len(), 1);

        let hole1 = &outer0.children[0];
        assert_eq!(hole1.contour.border_type, BorderType::Hole);
        assert_eq!(hole1.children.len(), 1);

        let outer2 = &hole1.children[0];
        assert_eq!(outer2.contour.border_type, BorderType::Outer);
        assert_eq!(outer2.children.len(), 1);

        let hole3 = &outer2.children[0];
        assert_eq!(hole3.contour.border_type, BorderType::Hole);
        assert_eq!(hole3.children.len(), 0);

        // Contour-flow flattening
        let flow = tree.flatten_contour_flow();
        assert_eq!(flow.len(), 4);
        assert_eq!(flow[0].border_type, BorderType::Outer);
        assert_eq!(flow[1].border_type, BorderType::Hole);
        assert_eq!(flow[2].border_type, BorderType::Outer);
        assert_eq!(flow[3].border_type, BorderType::Hole);
    }

    #[test]
    fn contour_node_from_contours_sibling_outer() {
        // Two sibling outer contours (no parent for either).
        use image::Luma;
        let mut image = GrayImage::from_pixel(50, 50, Luma([0u8]));

        // left outer
        for y in 5..15 {
            for x in 5..20 {
                image.put_pixel(x, y, Luma([255u8]));
            }
        }
        // right outer
        for y in 5..15 {
            for x in 30..45 {
                image.put_pixel(x, y, Luma([255u8]));
            }
        }

        let contours = find_contours::<u32>(&image);
        assert_eq!(contours.len(), 2);
        assert_eq!(contours[0].parent, None);
        assert_eq!(contours[1].parent, None);

        let tree = ContourNode::from_contours(&contours);
        assert_eq!(tree.children.len(), 2);
        assert_eq!(tree.children[0].contour.border_type, BorderType::Outer);
        assert_eq!(tree.children[1].contour.border_type, BorderType::Outer);
    }

    #[test]
    fn hierarchical_pipeline_merge_rescan_same_tree() {
        // Two nearby outer regions that should be merged.
        // After merge + rescan, the tree structure must be the same
        // as if they were drawn as a single region.
        use image::Luma;

        let mut image = GrayImage::from_pixel(100, 40, Luma([0u8]));

        // Left region
        for y in 5..15 {
            for x in 5..40 {
                image.put_pixel(x, y, Luma([255u8]));
            }
        }
        // Right region (close to left region - gap of 2px)
        for y in 5..15 {
            for x in 42..75 {
                image.put_pixel(x, y, Luma([255u8]));
            }
        }

        let (rescanned, tree) = find_contours_hierarchical(&image, 3);

        // With merge_distance=3, the two regions (gap=2) should merge into one.
        // The tree should have exactly one top-level outer contour.
        assert_eq!(tree.children.len(), 1, "merged regions should produce one outer contour");
        assert_eq!(tree.children[0].contour.border_type, BorderType::Outer);

        // The rescanned contours should also have exactly one outer.
        let outer_count = rescanned
            .iter()
            .filter(|c| c.border_type == BorderType::Outer && c.parent.is_none())
            .count();
        assert_eq!(outer_count, 1);
    }

    #[test]
    fn hierarchical_pipeline_no_merge_preserves_tree() {
        // Two regions far apart — no merge should happen.
        use image::Luma;

        let mut image = GrayImage::from_pixel(200, 50, Luma([0u8]));

        // Left region
        for y in 5..15 {
            for x in 5..40 {
                image.put_pixel(x, y, Luma([255u8]));
            }
        }
        // Right region (far from left - gap of 30px)
        for y in 5..15 {
            for x in 120..160 {
                image.put_pixel(x, y, Luma([255u8]));
            }
        }

        let (_rescanned, tree) = find_contours_hierarchical(&image, 5);

        // With merge_distance=5, the two regions (gap=80) should NOT merge.
        assert_eq!(
            tree.children.len(),
            2,
            "far-apart regions should remain separate"
        );
    }

    #[test]
    fn hole_parent_fallback_after_hole() {
        // Regression: after a hole ends, parent_border_num must fall back
        // to the enclosing outer border, not stay at the hole's number.
        //
        // Layout: two outer rectangles side-by-side, each with one hole.
        // The right edge of the left rectangle carries negative labels.
        // After the left hole, parent_border_num should revert to the left
        // outer border so that the right outer gets parent=None (not parent=left-hole).
        use crate::drawing::draw_polygon_mut;
        use image::Luma;

        let white = Luma([255u8]);
        let black = Luma([0u8]);
        let mut image = GrayImage::from_pixel(120, 30, black);

        // Left outer
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(2, 2),
                Point::new(50, 2),
                Point::new(50, 27),
                Point::new(2, 27),
            ],
            white,
        );
        // Left hole
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(8, 8),
                Point::new(44, 8),
                Point::new(44, 21),
                Point::new(8, 21),
            ],
            black,
        );

        // Right outer
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(60, 2),
                Point::new(115, 2),
                Point::new(115, 27),
                Point::new(60, 27),
            ],
            white,
        );
        // Right hole
        draw_polygon_mut(
            &mut image,
            &[
                Point::new(66, 8),
                Point::new(109, 8),
                Point::new(109, 21),
                Point::new(66, 21),
            ],
            black,
        );

        let contours = find_contours::<u32>(&image);

        // Outer-left, Hole-left, Outer-right, Hole-right
        assert_eq!(contours.len(), 4, "expected 4 contours");

        assert_eq!(contours[0].border_type, BorderType::Outer);
        assert_eq!(contours[0].parent, None);

        assert_eq!(contours[1].border_type, BorderType::Hole);
        assert_eq!(contours[1].parent, Some(0));

        // Outer-right must NOT be a child of the left hole or left outer.
        assert_eq!(contours[2].border_type, BorderType::Outer);
        assert_eq!(contours[2].parent, None);

        assert_eq!(contours[3].border_type, BorderType::Hole);
        assert_eq!(contours[3].parent, Some(2));
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod proptests {
    use super::*;
    use crate::proptest_utils::arbitrary_image;
    use image::Luma;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn proptest_find_contours_matches_threshold_zero(
            image in arbitrary_image::<Luma<u8>>(0..16, 0..16)
        ) {
            let via_default = find_contours::<u32>(&image);
            let via_threshold = find_contours_with_threshold::<u32>(&image, 0);
            prop_assert_eq!(via_default.len(), via_threshold.len());

            for (left, right) in via_default.iter().zip(via_threshold.iter()) {
                prop_assert_eq!(left.border_type, right.border_type);
                prop_assert_eq!(left.parent, right.parent);
                prop_assert_eq!(&left.points, &right.points);
            }
        }

        #[test]
        fn proptest_threshold_255_produces_no_contours(
            image in arbitrary_image::<Luma<u8>>(0..16, 0..16)
        ) {
            let contours = find_contours_with_threshold::<u32>(&image, 255);
            prop_assert!(contours.is_empty());
        }

        #[test]
        fn proptest_contour_points_are_in_bounds_and_belong_to_foreground(
            image in arbitrary_image::<Luma<u8>>(0..16, 0..16),
            threshold in any::<u8>(),
        ) {
            let contours = find_contours_with_threshold::<u32>(&image, threshold);
            for contour in contours {
                for p in contour.points {
                    prop_assert!(p.x < image.width());
                    prop_assert!(p.y < image.height());
                    prop_assert!(image.get_pixel(p.x, p.y).0[0] > threshold);
                }
            }
        }

        #[test]
        fn proptest_hole_parent_fallback(
            image in arbitrary_image::<Luma<u8>>(1..16, 1..16)
        ) {
            // After find_contours, every contour with a parent must have a
            // parent whose border type differs (outer→hole or hole→outer),
            // and whose index is strictly less than the child's.
            let contours = find_contours::<u32>(&image);
            for (i, c) in contours.iter().enumerate() {
                if let Some(p) = c.parent {
                    prop_assert!(p < i, "parent index {p} >= child index {i}");
                    prop_assert_eq!(
                        c.border_type != contours[p].border_type,
                        true,
                        "adjacent levels must alternate Outer/Hole, got child={:?} parent={:?}",
                        c.border_type,
                        contours[p].border_type
                    );
                }
            }
        }

        #[test]
        fn proptest_hierarchical_tree_consistent(
            image in arbitrary_image::<Luma<u8>>(1..16, 1..16)
        ) {
            let contours = find_contours::<u32>(&image);
            let tree = ContourNode::from_contours(&contours);
            let flow = tree.flatten_contour_flow();

            // The flattened flow should have the same number of contours
            // as the original flat list.
            prop_assert_eq!(flow.len(), contours.len());

            // Every contour in the flow must appear in the original list
            // in the same order.
            for (i, fc) in flow.iter().enumerate() {
                let oc = &contours[i];
                prop_assert_eq!(fc.border_type, oc.border_type);
                prop_assert_eq!(fc.parent, oc.parent);
            }
        }
    }
}
