import sys
import hashlib
import socket
import subprocess
import time
import webbrowser

from pathlib import Path
from importlib.metadata import version

from urllib.request import (
    build_opener,
    ProxyHandler
)


ROOT = Path(__file__).resolve().parent

HOST = "127.0.0.1"

PORT = 8501

STARTUP_TIMEOUT = 60

EXPECTED_HASHES = {'models/ppd_model.joblib': 'ec8d7815a9cbe170ac8b56b2dd93f144fef31c8191f665fc4fe17927440e0b58', 'models/input_schema.json': '6bbed4d74a54f3ccb25c3df9685502a6635a2c5975ca8ae24d8f12864732df7d', 'models/model_metadata.json': '73a2db52111f3123d88dd5e76bdb3445eb0eb6e596de4a1a376a91b1889656a1', 'ppd_inference.py': 'bb259d9016d9bb4f4ad153dc9a7458020fdab5865ed6b1c38ded4f9f2fefe64f', 'ppd_explainability_v2.py': '9a2c6b6437427b32a3cb62f75c6f5cd5bc536b472efc097d9be3f2211482c12b', 'app_xai.py': 'cb3b98c6a8f0fb6459daf77eb9c64053ba852026e47d4250855ac3acf8feb198'}
EXPECTED_STREAMLIT = '1.58.0'
EXPECTED_ALTAIR = '6.0.0'



def verify_environment():

    for relative_path, expected_hash in (
        EXPECTED_HASHES.items()
    ):

        path = ROOT / relative_path

        if not path.is_file():

            raise RuntimeError(
                f"Missing artifact: {relative_path}"
            )

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != expected_hash:

            raise RuntimeError(
                f"Checksum mismatch: {relative_path}"
            )


    if version("streamlit") != EXPECTED_STREAMLIT:

        raise RuntimeError(
            "Streamlit version mismatch."
        )

    if version("altair") != EXPECTED_ALTAIR:

        raise RuntimeError(
            "Altair version mismatch."
        )


    import ppd_inference
    import ppd_explainability_v2

    for module, filename in [

        (ppd_inference, "ppd_inference.py"),

        (
            ppd_explainability_v2,
            "ppd_explainability_v2.py"
        )

    ]:

        if Path(module.__file__).resolve() != (
            ROOT / filename
        ):

            raise RuntimeError(
                f"Unexpected module location: {filename}"
            )


    engine = ppd_inference.PPDModel()

    if engine.metadata["candidate_id"] != (
        "ENS|Stacking|F15-C01"
    ):

        raise RuntimeError(
            "Unexpected model candidate."
        )

    print("Model artifacts: Verified", flush=True)

    print("XAI artifacts: Verified", flush=True)

    print("Runtime dependencies: Verified", flush=True)

    print("PREFLIGHT PASSED", flush=True)


def verify_port():

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    ) as sock:

        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):

            sock.setsockopt(

                socket.SOL_SOCKET,

                socket.SO_EXCLUSIVEADDRUSE,

                1

            )

        try:

            sock.bind((HOST, PORT))

        except OSError as exc:

            raise RuntimeError(

                f"Port {PORT} is unavailable. "
                "Stop the previous website server."

            ) from exc


def wait_until_ready(process, url):

    deadline = time.monotonic() + STARTUP_TIMEOUT

    opener = build_opener(
        ProxyHandler({})
    )

    health_url = url + "/_stcore/health"

    while time.monotonic() < deadline:

        if process.poll() is not None:

            raise RuntimeError(

                "Streamlit exited before becoming ready. "
                f"Exit code: {process.returncode}"

            )

        try:

            with opener.open(
                health_url,
                timeout=1
            ) as response:

                healthy = (

                    response.status == 200

                    and response.read(32).strip() == b"ok"

                )

        except OSError:

            healthy = False


        if healthy and process.poll() is None:

            return


        time.sleep(0.25)


    raise RuntimeError(
        "Website startup timed out."
    )


def stop_server(process):

    if process.poll() is not None:

        return

    process.terminate()

    try:

        process.wait(timeout=5)

    except subprocess.TimeoutExpired:

        process.kill()

        process.wait(timeout=5)


def main():

    print("=" * 60)

    print("PPD RISK PREDICTION WEBSITE WITH XAI")

    print("=" * 60)


    try:

        verify_environment()

        if "--check" in sys.argv[1:]:

            return 0


        verify_port()

        url = f"http://{HOST}:{PORT}"

        print("\nStarting local website...", flush=True)

        print("Individual XAI: Enabled", flush=True)

        print("Waiting for server readiness...", flush=True)


        command = [

            sys.executable,

            "-B",

            "-m",

            "streamlit",

            "run",

            str(ROOT / "app_xai.py"),

            f"--server.address={HOST}",

            f"--server.port={PORT}",

            "--server.headless=true",

            f"--browser.serverAddress={HOST}",

            f"--browser.serverPort={PORT}",

            "--browser.gatherUsageStats=false"

        ]


        process = subprocess.Popen(

            command,

            cwd=str(ROOT),

            stdin=subprocess.DEVNULL

        )


        try:

            wait_until_ready(process, url)

            print(
                "\nSERVER READY",
                flush=True
            )

            print(
                f"Website URL: {url}",
                flush=True
            )


            if "--no-browser" not in sys.argv[1:]:

                try:

                    opened = webbrowser.open(
                        url,
                        new=2
                    )

                except Exception:

                    opened = False


                if opened:

                    print(
                        "Browser launch requested.",
                        flush=True
                    )

                else:

                    print(

                        "Automatic browser opening failed. "
                        f"Open {url} manually.",

                        flush=True

                    )


            print(
                "Local computer access only.",
                flush=True
            )

            print(
                "Press Ctrl+C to stop the website.",
                flush=True
            )

            return process.wait()


        finally:

            stop_server(process)


    except KeyboardInterrupt:

        print("\nWebsite stopped.")

        return 0


    except Exception as exc:

        print(f"\nLauncher error: {exc}")

        return 1


if __name__ == "__main__":

    sys.exit(main())
