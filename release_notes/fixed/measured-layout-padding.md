gpui: Exclude padding and borders from the known dimensions passed to
`request_measured_layout` callbacks. Elements with padding whose height depends
on their width got the wrong height.
