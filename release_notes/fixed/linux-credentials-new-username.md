gpui_platform_linux: Replace the stored credentials when `write_credentials` is called with
another username for the same key, and delete all of them in `delete_credentials`. The old
username and password stayed in the keyring and could be read back.
