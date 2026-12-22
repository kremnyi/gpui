gpui: End a press on an element that is hidden when the button is released, such as a
button shown with `group_hover`. It kept its `.active()` style when it was shown
again, and a later release over it counted as a click.
