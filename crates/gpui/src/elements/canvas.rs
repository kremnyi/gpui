use refineable::Refineable as _;

use crate::{
    App, Bounds, Display, Element, ElementId, GlobalElementId, InspectorElementId, Pixels, Style,
    StyleRefinement, Styled, Visibility, Window,
    element::{ElementBox, element_box},
};

/// Construct a canvas element with the given paint callback.
/// Useful for adding short term custom drawing to a view.
pub fn canvas<T>(
    prepaint: impl 'static + FnOnce(Bounds<Pixels>, &mut Window, &mut App) -> T,
    paint: impl 'static + FnOnce(Bounds<Pixels>, T, &mut Window, &mut App),
) -> Canvas<T> {
    Canvas {
        callbacks: element_box!((Some(prepaint), Some(paint)), dyn CanvasCallbacks<T>),
        style: StyleRefinement::default(),
    }
}

/// A canvas element, meant for accessing the low level paint API without defining a whole
/// custom element
pub struct Canvas<T> {
    callbacks: ElementBox<dyn CanvasCallbacks<T>>,
    style: StyleRefinement,
}

trait CanvasCallbacks<T> {
    fn prepaint(&mut self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) -> T;
    fn paint(&mut self, bounds: Bounds<Pixels>, state: T, window: &mut Window, cx: &mut App);
}

impl<T, P, F> CanvasCallbacks<T> for (Option<P>, Option<F>)
where
    P: FnOnce(Bounds<Pixels>, &mut Window, &mut App) -> T,
    F: FnOnce(Bounds<Pixels>, T, &mut Window, &mut App),
{
    fn prepaint(&mut self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) -> T {
        self.0.take().unwrap()(bounds, window, cx)
    }

    fn paint(&mut self, bounds: Bounds<Pixels>, state: T, window: &mut Window, cx: &mut App) {
        self.1.take().unwrap()(bounds, state, window, cx)
    }
}

impl<T: 'static> Element for Canvas<T> {
    type RequestLayoutState = Style;
    type PrepaintState = Option<T>;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (crate::LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.refine(&self.style);
        let layout_id = window.request_layout(style.clone(), [], cx);
        (layout_id, style)
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        style: &mut Style,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<T> {
        if style.display == Display::None {
            return None;
        }

        Some(window.with_element_opacity(style.opacity, |window| {
            window.with_text_style(style.text_style().cloned(), |window| {
                self.callbacks.prepaint(bounds, window, cx)
            })
        }))
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        style: &mut Style,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let Some(prepaint) = prepaint.take() else {
            return;
        };
        match style.visibility {
            Visibility::Visible => window.with_element_opacity(style.opacity, |window| {
                style.paint(bounds, window, cx, |window, cx| {
                    window.with_text_style(style.text_style().cloned(), |window| {
                        self.callbacks.paint(bounds, prepaint, window, cx)
                    })
                });
            }),
            Visibility::Hidden => {}
        }
    }
}

impl<T> Styled for Canvas<T> {
    fn style(&mut self) -> &mut crate::StyleRefinement {
        &mut self.style
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TestAppContext, black, fill, point, px, size};
    use std::{cell::Cell, rc::Rc};

    #[gpui::test]
    fn invisible_canvas_is_not_painted(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        let prepaint_size = Rc::new(Cell::new(None));
        let painted = Rc::new(Cell::new(false));

        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            let prepaint_size = prepaint_size.clone();
            let painted = painted.clone();
            canvas(
                move |bounds, _, _| prepaint_size.set(Some(bounds.size)),
                move |_, _, _, _| painted.set(true),
            )
            .size(px(10.))
            .bg(black())
            .invisible()
        });

        assert_eq!(prepaint_size.get(), Some(size(px(10.), px(10.))));
        assert!(!painted.get());
        window.update(|window, _| assert!(window.rendered_frame.scene.quads.is_empty()));
    }

    #[gpui::test]
    fn hidden_canvas_skips_both_callbacks(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        let prepainted = Rc::new(Cell::new(false));
        let painted = Rc::new(Cell::new(false));

        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            let prepainted = prepainted.clone();
            let painted = painted.clone();
            canvas(
                move |_, _, _| prepainted.set(true),
                move |_, _, window, _| {
                    painted.set(true);
                    let bounds = Bounds::new(point(px(5.), px(5.)), size(px(10.), px(10.)));
                    window.paint_quad(fill(bounds, black()));
                },
            )
            .size(px(10.))
            .hidden()
        });

        window.update(|window, _| {
            assert_eq!(
                (
                    prepainted.get(),
                    painted.get(),
                    window.rendered_frame.scene.quads.len()
                ),
                (false, false, 0),
                "Скрытый Canvas должен пропускать обе фазы и не добавлять quad в сцену",
            );
        });
    }

    #[gpui::test]
    fn canvas_applies_its_text_style_to_both_callbacks(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        let prepaint_color = Rc::new(Cell::new(None));
        let paint_color = Rc::new(Cell::new(None));

        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            let prepaint_color = prepaint_color.clone();
            let paint_color = paint_color.clone();
            canvas(
                move |_, window, _| prepaint_color.set(Some(window.text_style().color)),
                move |_, _, window, _| paint_color.set(Some(window.text_style().color)),
            )
            .size(px(10.))
            .text_color(crate::red())
        });

        assert_eq!(
            (prepaint_color.get(), paint_color.get()),
            (Some(crate::red()), Some(crate::red()))
        );
    }

    #[gpui::test]
    fn canvas_applies_its_opacity_to_both_callbacks(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        let prepaint_opacity = Rc::new(Cell::new(None));

        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            let prepaint_opacity = prepaint_opacity.clone();
            canvas(
                move |_, window, _| prepaint_opacity.set(Some(window.element_opacity())),
                |bounds, _, window, _| window.paint_quad(fill(bounds, black())),
            )
            .size(px(10.))
            .opacity(0.5)
        });

        assert_eq!(prepaint_opacity.get(), Some(0.5));
        window.update(|window, _| {
            let quad = window
                .rendered_frame
                .scene
                .quads
                .last()
                .expect("the canvas should paint its quad");
            assert_eq!(quad.background.solid.a, 0.5);
        });
    }
}
