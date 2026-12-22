gpui_http_client: Report the length of empty and in-memory `AsyncBody` values,
so that HTTP clients can send `Content-Length` instead of a chunked body.
