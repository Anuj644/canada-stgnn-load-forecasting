"""Execute study notebooks sequentially, saving outputs even when a cell fails."""
import argparse
from pathlib import Path
import sys
import os

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", nargs="*", default=["01_brazil_v2_dataset_study.ipynb", "02_canada_dataset_study.ipynb", "03_dataset_comparison.ipynb"])
    parser.add_argument("--in-process", action="store_true", help="Execute with IPython without a separate kernel/server")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for name in args.notebooks:
        path = root / "notebooks" / name
        notebook = nbformat.read(path, as_version=4)
        print(f"Executing {name}", flush=True)
        if args.in_process:
            from IPython.core.interactiveshell import InteractiveShell
            from IPython.utils.capture import capture_output
            shell = InteractiveShell.instance()
            shell.user_ns.clear()
            shell.user_ns.update(__name__="__main__")
            shell.init_user_ns()
            os.chdir(root)
            try:
                for number, cell in enumerate(notebook.cells):
                    if cell.cell_type != "code":
                        continue
                    print(f"  cell {number + 1}/{len(notebook.cells)}", flush=True)
                    with capture_output() as captured:
                        result = shell.run_cell(cell.source, store_history=False)
                    cell.execution_count = number + 1
                    cell.outputs = []
                    if captured.stdout:
                        cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
                    if captured.stderr:
                        cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
                    for output in captured.outputs:
                        cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
                    error = result.error_before_exec or result.error_in_exec
                    if error:
                        cell.outputs.append(nbformat.v4.new_output("error", ename=type(error).__name__, evalue=str(error), traceback=[str(error)]))
                        raise RuntimeError(f"{name}, cell {number + 1}: {error}") from error
            finally:
                nbformat.write(notebook, path)
            print(f"Completed {name}", flush=True)
            continue
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv[0] = sys.executable
        client = NotebookClient(notebook, km=manager, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(root)}},
                                extra_arguments=["--HistoryManager.hist_file=:memory:"])
        try:
            client.execute()
        finally:
            nbformat.write(notebook, path)
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        print(f"Completed {name}", flush=True)


if __name__ == "__main__":
    main()
