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

## The command

`secret-tool-store` hands secrets to the programs that need them, never to the caller. The
namespace is `--namespace` or `SECRET_TOOL_STORE_NAMESPACE`.

```sh
secret-tool-store run --secret DB_PASSWORD=database:password -- my-app --migrate
my-token-generator | secret-tool-store store api:token
secret-tool-store store api:token -- my-token-generator
secret-tool-store clear api:token
SECRET_TOOL_STORE_ITEM=server:password SUDO_ASKPASS=$(command -v secret-tool-store-askpass) sudo -A true
```

- `run` puts each secret in the command's environment and passes its output and exit status
  through.
- `store` saves what a command prints on stdout, or stdin; one trailing newline is dropped, and
  a command that exits non-zero stores nothing. It prints `{"stored": "ENTRY:FIELD"}`.
- `clear` prints `{"cleared": "ENTRY:FIELD", "was_present": true|false}`.
- `askpass` (also the bare program `secret-tool-store-askpass`) prints the secret
  `SECRET_TOOL_STORE_ITEM` names, for programs that ask for a
  password themselves: `sudo -A` through `SUDO_ASKPASS`, ssh through `SSH_ASKPASS` with
  `SSH_ASKPASS_REQUIRE=force`.

An item is `ENTRY:FIELD`, split at the last colon. Errors go to stderr and exit 1.
