# secret-tool-store

Store, read and clear secrets in the desktop keyring (the Secret Service, through
`secret-tool` from libsecret-tools), so a program never writes a secret to a file.

- A value travels on a pipe, never as a command argument, and never appears in an error.
- An item is addressed by `service`, `entry` and `field` attributes; every attribute is a
  bounded single line.
- `store` reads the value back and compares the exact bytes; `clear` confirms the item is
  gone. A locked keyring or a missing session bus is an error, never read as "not found".

```python
from secret_tool_store import SecretStore

store = SecretStore(namespace="my-app")
store.store("database", "password", value)
password = store.lookup("database", "password")
store.clear("database", "password")
```

`SecretError` (a `ValueError`) is the only error raised; its messages never contain a value.
