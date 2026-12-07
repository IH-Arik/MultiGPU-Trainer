"""Allow launching via `python -m multigpu_trainer`."""

import utils.clients
import utils.http_session
import utils.transport
import utils.session
from .app import main

if __name__ == "__main__":
    main()
