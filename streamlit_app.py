"""Streamlit Community Cloud entry point.

Cloud runs the file at the repo root; keep it a thin shim so all app logic
lives in the installable package (``autopipeline.webapp``). Locally you can run
either this file or the module:

    streamlit run streamlit_app.py
"""

from autopipeline.webapp import main

main()
