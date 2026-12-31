pub fn legacy_sort<T>(items: &mut [T], key: impl Fn(&T) -> i32) {
    if items.len() > 1 {
        quick_sort(items, 0, items.len() - 1, &key);
    }
}

fn quick_sort<T>(items: &mut [T], mut left: usize, mut right: usize, key: &impl Fn(&T) -> i32) {
    while left < right {
        let (mut low, mut high) = (left, right);
        let middle = low + (high - low) / 2;
        for (a, b) in [(low, middle), (low, high), (middle, high)] {
            if key(&items[a]) > key(&items[b]) {
                items.swap(a, b);
            }
        }
        while low <= high {
            while key(&items[low]) < key(&items[middle]) {
                low += 1;
            }
            while key(&items[middle]) < key(&items[high]) {
                high -= 1;
            }
            if low > high {
                break;
            }
            items.swap(low, high);
            low += 1;
            high = high.saturating_sub(1);
        }

        if high.saturating_sub(left) <= right.saturating_sub(low) {
            quick_sort(items, left, high, key);
            left = low;
        } else {
            quick_sort(items, low, right, key);
            right = high;
        }
    }
}
