"""Entry point: python -m vcenter.web"""

import uvicorn

from vcenter.config import load_env_config
from vcenter.web.app import app

# Non-secret settings only; VCENTER_PASSWORD_RO comes from the process (secret manager).
load_env_config()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
