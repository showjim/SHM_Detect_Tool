# -*- coding: utf-8 -*-
import hmac

import os, json, re, sys
import tempfile
import uuid
from pathlib import Path
from datetime import datetime
import streamlit as st
from shm_detect_tool import __version__
from shm_detect_tool import backend as shm_backend

BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_NPZ = os.path.join(BUNDLE_DIR, 'shm_detect_tool', 'state_dict_v2.npz')
DEFAULT_MODEL_V2 = os.path.join(BUNDLE_DIR, 'shm_detect_tool', 'state_dict_v2.pth')
DEFAULT_MODEL_V1 = os.path.join(BUNDLE_DIR, 'shm_detect_tool', 'state_dict.pth')
DEFAULT_MODEL = (
    DEFAULT_MODEL_NPZ if os.path.exists(DEFAULT_MODEL_NPZ)
    else DEFAULT_MODEL_V2 if os.path.exists(DEFAULT_MODEL_V2)
    else DEFAULT_MODEL_V1
)


@st.cache_resource
def load_cached_model(model_path: str):
    return shm_backend.load_inference_model(model_path)[0]


class Application():
    def __init__(self):
        self.sites_in_log_list = []

    def read_shm_log(self, filename, config_details, send_log):
        """Parse shmoo log → intermediate CSV. Delegates to backend."""
        csv_path, sites_list = shm_backend.read_shm_log(
            filename, config_details, send_log)
        self.sites_in_log_list = sites_list
        return csv_path

    def cnn_net(self, log_path, config, send_log, mode='test',
                isParallelPlot='Disable', model_path=DEFAULT_MODEL):
        """Run shmoo analysis. Delegates to backend."""
        if mode == 'test':
            report_name = shm_backend.analyse_shmoo(
                log_path=log_path,
                config=config,
                model_path=model_path,
                parallel_gap=isParallelPlot,
                logger=send_log,
                cleanup_csv=True,
            )
            return report_name

        elif mode == 'training':
            net, test_iter = shm_backend.train_model(logger=send_log)
            send_log("Training complete.")


def check_password():
    """Returns `True` if the user had the correct password."""

    try:
        secret_pw = st.secrets.get("password", "")
    except Exception:
        secret_pw = ""

    def password_entered():
        """Checks whether a password entered by the user is correct."""
        if hmac.compare_digest(st.session_state["password"], secret_pw):
            st.session_state["password_correct"] = True
            del st.session_state["password"]  # Don't store the password.
        else:
            st.session_state["password_correct"] = False

    # Return True if the password is validated.
    if st.session_state.get("password_correct", False) or secret_pw == "":
        return True

    # Show input for password.
    st.text_input(
        "Password", type="password", on_change=password_entered, key="password"
    )
    if "password_correct" in st.session_state:
        st.error("😕 Password incorrect")
    return False


def main(app):
    st.set_page_config(page_title="SHM Detect Tool",  # page_icon=":material/robot_2:",
                       layout='wide', initial_sidebar_state='auto')
    st.title(f"SHM Detect Tool Beta V{__version__}")
    st.caption('Powered by Streamlit, written by Jerry Zhou')
    st.subheader("", divider='rainbow')

    with st.expander("Disclaimer", True):
        st.warning("""The developer of this efficiency tool has taken all reasonable measures to ensure its quality and functionality. However, it is provided "as is" and the developer makes no representations or warranties of any kind, express or implied, as to its accuracy, reliability, or suitability for a particular purpose.

The user assumes all risks associated with the use of this tool, and the developer will not be liable for any damages, including but not limited to direct, indirect, special, incidental, or consequential damages, arising out of the use or inability to use this tool.

The developer welcomes feedback and bug reports from users. If you encounter any issues or have any suggestions, please open an issue on GitHub or email zhouchao486@gmail.com. Your input will help us improve the tool and provide a better user experience.

By ENTERING PASSWORD "teradyne" of this tool, you acknowledge that you have read and understood this disclaimer and agree to be bound by its terms.""",
                   icon="⚠️")

    if not check_password():
        st.stop()  # Do not continue if check_password is not True.

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:12]
    WorkPath = os.path.join(
        tempfile.gettempdir(), "shm_detect_tool",
        st.session_state["session_id"])
    os.makedirs(WorkPath, exist_ok=True)

    # Sidebar for menu options
    with st.sidebar:
        st.header("Help")
        if st.button("About"):
            st.info(
                "Thank you for using!\nCreated by Jerry Zhou.\nAny suggestions please mail zhouchao486@gmail.com")

    # Session state initialization
    if "shm_detect_logprint" not in st.session_state:
        st.session_state["shm_detect_logprint"] = ''
    if "shm_analyse_result" not in st.session_state:
        st.session_state["shm_analyse_result"] = ''
    if "shm_corr_result" not in st.session_state:
        st.session_state["shm_corr_result"] = ''
    if "JsonConfig" not in st.session_state:
        st.session_state["JsonConfig"] = {}
    if "FilePaths" not in st.session_state:
        st.session_state["FilePaths"] = []

    # Main UI Components
    st.subheader('Step 1. Upload Config Setting')
    json_file = st.file_uploader("Upload JSON", type=["json"], )
    if json_file:
        # Load config values
        config_details = json.load(json_file)
        st.session_state["JsonConfig"] = config_details
        st.json(config_details)

    st.subheader('Step 2. Pre-process Shmoo to CSV format')
    file_paths = st.file_uploader("Upload Shmoo Log", type=["txt"], accept_multiple_files=True)
    if st.button("Upload Shmoo Log"):
        if file_paths is not None and len(file_paths) > 0:
            # save file
            with st.spinner('Reading file'):
                uploaded_paths = []
                for file_path in file_paths:
                    uploaded_path = os.path.join(WorkPath, file_path.name)
                    uploaded_paths.append(uploaded_path)
                    with open(uploaded_path, mode="wb") as f:
                        f.write(file_path.getbuffer())
                if os.path.exists(uploaded_path) == True:
                    st.session_state.FilePaths = uploaded_paths
                    st.write(f"✅ {Path(uploaded_path).name} uploaded")

    with st.expander("Run Logs"):
        log_text_area = st.empty()

    def send_log(data_log):
        st.session_state["shm_detect_logprint"] += f'{datetime.now()} - {data_log}\n'
        log_text_area.code(st.session_state["shm_detect_logprint"])

    st.subheader('Step 3. Run to analyse CHAR log', divider="violet")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('#### Step 3A. Analyse Shmoo result')
        isParallelPlot = st.select_slider(label="`Enable Parallel Plot`",
                                         options=["Disable", "15", "25"],
                                         value="Disable"
                                         )
        if st.button('Analyse Shmoo Result'):
            config_details = st.session_state["JsonConfig"]
            file_paths = st.session_state["FilePaths"]
            if not config_details or not file_paths:
                st.warning("Please upload both JSON config and Shmoo log first.")
            else:
                report_name = shm_backend.analyse_shmoo(
                    log_path=file_paths[-1],
                    config=config_details,
                    model_path=DEFAULT_MODEL,
                    parallel_gap=isParallelPlot,
                    logger=send_log,
                    cleanup_csv=True,
                    model=load_cached_model(DEFAULT_MODEL),
                )
                st.session_state["shm_analyse_result"] = report_name

        result_file_path = st.session_state["shm_analyse_result"]
        if bool(result_file_path) and os.path.exists(result_file_path):
            result_file_name = os.path.basename(result_file_path)
            with open(result_file_path, "rb") as file:
                btn = st.download_button(
                    label="Download Result XLSX File",
                    data=file,
                    file_name=result_file_name,
                    mime="application/octet-stream"
                )

    with col2:
        st.markdown('#### Step 3B. Compare CHAR log')
        site_lbl = st.text_input("`Specify the site to process for each file`",
                                 placeholder="Like 0,1;0,2; Or leave blank to process all sites...")
        interval_columns = st.text_input("`Specify the gap between sites`", placeholder="25", value="25")
        if st.button('Generate CHAR correlation report'):
            file_paths = st.session_state.FilePaths
            config_details = st.session_state.JsonConfig
            if not config_details or not file_paths:
                st.warning("Please upload both JSON config and Shmoo log first.")
            elif not interval_columns.strip().isdigit() or int(interval_columns) <= 0:
                st.warning("Please specify a positive integer gap between sites.")
            else:
                char_corr_report_name = shm_backend.correlate_char_logs(
                    file_paths=file_paths,
                    config=config_details,
                    site_labels=site_lbl,
                    gap=int(interval_columns),
                    output_dir=WorkPath,
                    logger=send_log,
                )
                st.session_state["shm_corr_result"] = char_corr_report_name

        corr_result_file_path = st.session_state["shm_corr_result"]
        if bool(corr_result_file_path) and os.path.exists(corr_result_file_path):
            corr_result_file_name = os.path.basename(corr_result_file_path)
            with open(corr_result_file_path, "rb") as file:
                char_corr_btn = st.download_button(
                    label="Download CHAR Corr XLSX File",
                    data=file,
                    file_name=corr_result_file_name,
                    mime="application/octet-stream"
                )


# Run the main function
if __name__ == "__main__":
    app = Application()
    main(app)
