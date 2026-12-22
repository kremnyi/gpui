#[gpui::test]
fn tasks_of_every_context_can_run_during_teardown(
    _first: &mut gpui::TestAppContext,
    second: &mut gpui::App,
) {
    second.spawn(async move |cx| cx.update(|_| ())).detach();
}
