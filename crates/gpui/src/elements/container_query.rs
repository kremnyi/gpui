//! A container query element, in the spirit of CSS container queries.
//! The element's own size is determined solely by its style and the space
//! offered by its parent.

use refineable::Refineable as _;

use crate::{
    AnyElement, App, AvailableSpace, Bounds, Display, Element, ElementId, GlobalElementId,
    InspectorElementId, IntoElement, LayoutId, Pixels, Size, Style, StyleRefinement, Styled,
    Visibility, Window, relative,
};

/// Construct a container query element with the given render callback.
/// The callback receives the size the element was assigned during layout and
/// returns the contents to display within it.
///
/// By default the element fills its parent (equivalent to `.size_full()`);
/// use the [`Styled`] methods to size it differently. Because the contents
/// don't exist until after layout, they cannot influence the element's size.
///
/// # Example
///
/// ```
/// # use gpui::{container_query, div, px, IntoElement, ParentElement};
/// container_query(|size, _window, _cx| {
///     if size.width < px(240.) {
///         div().child("Narrow layout")
///     } else {
///         div().child("Wide layout")
///     }
/// });
/// ```
pub fn container_query<E>(
    render: impl 'static + FnOnce(Size<Pixels>, &mut Window, &mut App) -> E,
) -> ContainerQuery
where
    E: IntoElement,
{
    let mut base_style = StyleRefinement::default();
    base_style.size.width = Some(relative(1.).into());
    base_style.size.height = Some(relative(1.).into());

    ContainerQuery {
        render: Some(Box::new(|size, window, cx| {
            render(size, window, cx).into_any_element()
        })),
        style: base_style,
    }
}

/// A container query element, created with [`container_query`].
pub struct ContainerQuery {
    render: Option<Box<dyn FnOnce(Size<Pixels>, &mut Window, &mut App) -> AnyElement>>,
    style: StyleRefinement,
}

impl Element for ContainerQuery {
    type RequestLayoutState = Style;
    type PrepaintState = Option<AnyElement>;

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
    ) -> (LayoutId, Self::RequestLayoutState) {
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
        style: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        if style.display == Display::None {
            return None;
        }
        let render = self.render.take()?;
        let mask = style.overflow_mask(bounds, window.rem_size());
        window.with_element_opacity(style.opacity, |window| {
            window.with_text_style(style.text_style().cloned(), |window| {
                window.with_content_mask(mask, |window| {
                    let mut child = render(bounds.size, window, cx);
                    child.layout_as_root(bounds.size.map(AvailableSpace::Definite), window, cx);
                    child.prepaint_at(bounds.origin, window, cx);
                    Some(child)
                })
            })
        })
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        style: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let Some(child) = prepaint else {
            return;
        };
        match style.visibility {
            Visibility::Visible => window.with_element_opacity(style.opacity, |window| {
                style.paint(bounds, window, cx, |window, cx| {
                    let mask = style.overflow_mask(bounds, window.rem_size());
                    window.with_text_style(style.text_style().cloned(), |window| {
                        window.with_content_mask(mask, |window| child.paint(window, cx))
                    })
                });
            }),
            Visibility::Hidden => {}
        }
    }
}

impl Styled for ContainerQuery {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}

#[cfg(test)]
mod tests {
    use super::ContainerQuery;
    use crate::{TestAppContext, black, canvas, container_query, point, prelude::*, px, red, size};
    use std::{cell::Cell, rc::Rc};

    #[gpui::test]
    fn query_styles_apply_to_the_element_and_its_contents(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let contents = Rc::new(Cell::new(None));
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            let contents = contents.clone();
            container_query(move |_, _, _| {
                canvas(
                    |_, _, _| {},
                    move |_, _, window, _| {
                        contents.set(Some((
                            window.text_style().color,
                            window.element_opacity(),
                            window.content_mask().bounds.size,
                        )));
                    },
                )
            })
            .size(px(50.))
            .bg(black())
            .text_color(red())
            .opacity(0.5)
            .overflow_hidden()
        });
        assert_eq!(contents.get(), Some((red(), 0.5, size(px(50.), px(50.)))));
        cx.update(|window, _| {
            let [background] = window.rendered_frame.scene.quads.as_slice() else {
                panic!("expected only the background");
            };
            assert_eq!(background.background, black().opacity(0.5).into());
        });
    }

    #[gpui::test]
    fn hidden_and_invisible_queries_paint_nothing(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let cases: [(fn(ContainerQuery) -> ContainerQuery, usize, usize); 3] = [
            (|query| query, 1, 1),
            (Styled::hidden, 0, 0),
            (Styled::invisible, 1, 0),
        ];
        for (case, (style, expected_renders, expected_paints)) in cases.into_iter().enumerate() {
            let renders = Rc::new(Cell::new(0));
            let paints = Rc::new(Cell::new(0));
            cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                let renders = renders.clone();
                let paints = paints.clone();
                style(container_query(move |_, _, _| {
                    renders.set(renders.get() + 1);
                    canvas(|_, _, _| {}, move |_, _, _, _| paints.set(paints.get() + 1))
                }))
            });
            assert_eq!(
                (renders.get(), paints.get()),
                (expected_renders, expected_paints),
                "case {case}"
            );
        }
    }
}
