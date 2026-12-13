"""Support python -m anamnema without a second command implementation."""

from anamnema.entrypoint import main

raise SystemExit(main())
