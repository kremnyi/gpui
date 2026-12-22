gpui: Load images in `list` rows, `uniform_list` rows and cached views only
through the enclosing `image_cache` element's cache, instead of also keeping a
copy in the global asset cache.
