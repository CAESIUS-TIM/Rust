//! Range Minimum Query (RMQ) Implementation
//!
//! This module provides an efficient implementation of a Range Minimum Query data structure using a
//! segment tree approach. It allows for both querying the minimum value within a specified subarray
//! and updating individual elements, all in O(log n) time per operation.
//!
//! The segment tree is built in O(n) time and uses O(n) space, making it suitable for dynamic data
//! where updates are required. For purely static data with many queries, a sparse table may offer
//! faster O(1) queries at the cost of O(n log n) space.
//!
//! References: [Wikipedia](https://en.wikipedia.org/wiki/Segment_tree)

use std::cmp::PartialOrd;

/// Custom error type for invalid range queries.
#[derive(Debug, PartialEq, Eq)]
pub enum RangeError {
    /// Indicates that the provided range is invalid (start index is not less than end index).
    InvalidRange,
    /// Indicates that one or more indices are out of bounds for the data.
    IndexOutOfBound,
}

/// A data structure for efficiently answering range minimum queries on dynamic data.
///
/// The segment tree supports both queries and point updates in O(log n) time.
pub struct SegmentTreeRMQ<T: PartialOrd + Copy> {
    /// The original input data on which range queries are performed.
    data: Vec<T>,
    /// The segment tree stored as a flat array. The root is at index 1,
    /// and children of node `i` are at `2*i` and `2*i+1`.
    /// Each node stores the minimum value of its segment.
    tree: Vec<Option<T>>,
    /// Size of the original data.
    n: usize,
}

impl<T: PartialOrd + Copy> SegmentTreeRMQ<T> {
    /// Creates a new `SegmentTreeRMQ` instance from the provided input data.
    ///
    /// # Arguments
    ///
    /// * `input` - A slice of elements of type `T` that implement `PartialOrd` and `Copy`.
    ///
    /// # Returns
    ///
    /// A `SegmentTreeRMQ` instance that can be used to perform range minimum queries
    /// and point updates.
    ///
    /// # Panics
    ///
    /// Panics if the input slice is empty, as the segment tree requires at least one element.
    pub fn new(input: &[T]) -> Self {
        assert!(!input.is_empty(), "Input slice must not be empty");
        let data = input.to_vec();
        let n = data.len();
        let mut tree = vec![None; 4 * n];
        Self::build(&mut tree, &data, 1, 0, n - 1);
        SegmentTreeRMQ { data, tree, n }
    }

    /// Recursively builds the segment tree.
    ///
    /// # Arguments
    ///
    /// * `tree` - The segment tree array to fill.
    /// * `data` - The original input data.
    /// * `node` - The current node index in the tree (1-indexed).
    /// * `l` - The left boundary of the node's segment (inclusive).
    /// * `r` - The right boundary of the node's segment (inclusive).
    fn build(tree: &mut [Option<T>], data: &[T], node: usize, l: usize, r: usize) {
        if l == r {
            tree[node] = Some(data[l]);
            return;
        }
        let mid = (l + r) / 2;
        Self::build(tree, data, node * 2, l, mid);
        Self::build(tree, data, node * 2 + 1, mid + 1, r);
        tree[node] = Some(std::cmp::min(
            tree[node * 2].unwrap(),
            tree[node * 2 + 1].unwrap(),
        ));
    }

    /// Retrieves the minimum value in the specified range [start, end).
    ///
    /// # Arguments
    ///
    /// * `start` - The starting index of the range (inclusive).
    /// * `end` - The ending index of the range (exclusive).
    ///
    /// # Returns
    ///
    /// * `Ok(T)` - The minimum value found in the specified range.
    /// * `Err(RangeError)` - An error indicating the reason for failure, such as an invalid range
    ///   or indices out of bounds.
    pub fn get_range_min(&self, start: usize, end: usize) -> Result<T, RangeError> {
        if start >= end {
            return Err(RangeError::InvalidRange);
        }
        if start >= self.n || end > self.n {
            return Err(RangeError::IndexOutOfBound);
        }
        Ok(self.query_range(1, 0, self.n - 1, start, end - 1))
    }

    /// Recursively queries the minimum value in the segment [ql, qr].
    ///
    /// # Arguments
    ///
    /// * `node` - The current node index.
    /// * `l` - The left boundary of the current node's segment.
    /// * `r` - The right boundary of the current node's segment.
    /// * `ql` - The query left boundary (inclusive).
    /// * `qr` - The query right boundary (inclusive).
    ///
    /// # Returns
    ///
    /// The minimum value in the queried range.
    fn query_range(&self, node: usize, l: usize, r: usize, ql: usize, qr: usize) -> T {
        if ql <= l && r <= qr {
            return self.tree[node].unwrap();
        }
        let mid = (l + r) / 2;
        if qr <= mid {
            self.query_range(node * 2, l, mid, ql, qr)
        } else if ql > mid {
            self.query_range(node * 2 + 1, mid + 1, r, ql, qr)
        } else {
            let left_min = self.query_range(node * 2, l, mid, ql, qr);
            let right_min = self.query_range(node * 2 + 1, mid + 1, r, ql, qr);
            std::cmp::min(left_min, right_min)
        }
    }

    /// Updates the value at the specified index.
    ///
    /// # Arguments
    ///
    /// * `index` - The index of the element to update.
    /// * `value` - The new value to set at the given index.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    pub fn update(&mut self, index: usize, value: T) {
        assert!(index < self.n, "Index out of bounds");
        self.data[index] = value;
        self.update_tree(1, 0, self.n - 1, index, value);
    }

    /// Recursively updates the segment tree after a point change.
    ///
    /// # Arguments
    ///
    /// * `node` - The current node index.
    /// * `l` - The left boundary of the current node's segment.
    /// * `r` - The right boundary of the current node's segment.
    /// * `idx` - The index being updated.
    /// * `val` - The new value.
    fn update_tree(&mut self, node: usize, l: usize, r: usize, idx: usize, val: T) {
        if l == r {
            self.tree[node] = Some(val);
            return;
        }
        let mid = (l + r) / 2;
        if idx <= mid {
            self.update_tree(node * 2, l, mid, idx, val);
        } else {
            self.update_tree(node * 2 + 1, mid + 1, r, idx, val);
        }
        self.tree[node] = Some(std::cmp::min(
            self.tree[node * 2].unwrap(),
            self.tree[node * 2 + 1].unwrap(),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_query_tests() {
        let rmq = SegmentTreeRMQ::new(&[1, 3, 6, 123, 7, 235, 3, -4, 6, 2]);

        assert_eq!(rmq.get_range_min(1, 6), Ok(3));
        assert_eq!(rmq.get_range_min(0, 10), Ok(-4));
        assert_eq!(rmq.get_range_min(8, 9), Ok(6));
        assert_eq!(rmq.get_range_min(4, 3), Err(RangeError::InvalidRange));
        assert_eq!(rmq.get_range_min(0, 1000), Err(RangeError::IndexOutOfBound));
        assert_eq!(
            rmq.get_range_min(1000, 1001),
            Err(RangeError::IndexOutOfBound)
        );
    }

    #[test]
    fn float_query_tests() {
        let rmq = SegmentTreeRMQ::new(&[0.4, -2.3, 0.0, 234.22, 12.2, -3.0]);

        assert_eq!(rmq.get_range_min(0, 6), Ok(-3.0));
        assert_eq!(rmq.get_range_min(0, 4), Ok(-2.3));
        assert_eq!(rmq.get_range_min(3, 5), Ok(12.2));
        assert_eq!(rmq.get_range_min(2, 3), Ok(0.0));
        assert_eq!(rmq.get_range_min(4, 3), Err(RangeError::InvalidRange));
        assert_eq!(rmq.get_range_min(0, 1000), Err(RangeError::IndexOutOfBound));
        assert_eq!(
            rmq.get_range_min(1000, 1001),
            Err(RangeError::IndexOutOfBound)
        );
    }

    #[test]
    fn update_tests() {
        let mut rmq = SegmentTreeRMQ::new(&[5, 2, 8, 1, 9, 3]);

        assert_eq!(rmq.get_range_min(0, 6), Ok(1));
        rmq.update(3, 10); // change index 3 from 1 to 10
        assert_eq!(rmq.get_range_min(0, 6), Ok(2));
        rmq.update(1, 0);
        assert_eq!(rmq.get_range_min(0, 6), Ok(0));
        rmq.update(5, -5);
        assert_eq!(rmq.get_range_min(0, 6), Ok(-5));
    }

    #[test]
    fn edge_cases() {
        // Single element
        let rmq = SegmentTreeRMQ::new(&[42]);
        assert_eq!(rmq.get_range_min(0, 1), Ok(42));
        assert_eq!(rmq.get_range_min(0, 0), Err(RangeError::InvalidRange));

        // Two elements
        let rmq = SegmentTreeRMQ::new(&[10, 20]);
        assert_eq!(rmq.get_range_min(0, 1), Ok(10));
        assert_eq!(rmq.get_range_min(0, 2), Ok(10));
        assert_eq!(rmq.get_range_min(1, 2), Ok(20));
    }

    #[test]
    #[should_panic(expected = "Input slice must not be empty")]
    fn empty_input_panics() {
        let _rmq: SegmentTreeRMQ<i32> = SegmentTreeRMQ::new(&[]);
    }

    #[test]
    #[should_panic(expected = "Index out of bounds")]
    fn update_out_of_bounds_panics() {
        let mut rmq = SegmentTreeRMQ::new(&[1, 2, 3]);
        rmq.update(5, 10);
    }
}
