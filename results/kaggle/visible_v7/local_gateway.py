"""Local stand-in for the Kaggle gateway sidecar: competition-mode REST API."""
import os
from arc_agi import Arcade, OperationMode
from arc_agi.server import create_app

arcade = Arcade(operation_mode=OperationMode.OFFLINE)
app, api = create_app(arcade, competition_mode=True)
app.run(host="127.0.0.1", port=8001, threaded=True)
