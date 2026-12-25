import os
import posixpath
from typing import List, Optional

from lazyllm import LOG, config
from lazyllm.tools.sandbox.sandbox_base import LazyLLMSandboxBase, _SandboxResult

config.add('sandbox_floo_api_key', str, '', 'SANDBOX_FLOO_API_KEY')
config.add('sandbox_floo_app_name', str, 'lazyllm-sandbox', 'SANDBOX_FLOO_APP_NAME')

# The floo-sandbox SDK reads its key from FLOO_API_KEY; Floo also documents
# FLOO_KEY as the API-key variable, so both are accepted here and bridged.
_API_KEY_ENV_VARS = ('FLOO_KEY', 'FLOO_API_KEY')
_WORKDIR = '/tmp/lazyllm_sandbox'


class FlooSandbox(LazyLLMSandboxBase):
    __lazyllm_registry_key__ = 'sandbox_floo'
    SUPPORTED_LANGUAGES: List[str] = ['python', 'bash']

    def __init__(self, api_key: str = None, app_name: str = None, timeout: int = 300,
                 run_timeout: int = 60, output_dir_path: Optional[str] = None,
                 project_dir: str = None, return_sandbox_result: bool = False,
                 return_trace: bool = False):
        super().__init__(output_dir_path=output_dir_path, return_trace=return_trace,
                         project_dir=project_dir, return_sandbox_result=return_sandbox_result)
        self._api_key = api_key or config['sandbox_floo_api_key'] or self._key_from_env()
        self._app_name = app_name or config['sandbox_floo_app_name']
        self._timeout = timeout
        self._run_timeout = run_timeout

    @staticmethod
    def _key_from_env() -> str:
        for name in _API_KEY_ENV_VARS:
            if os.environ.get(name):
                return os.environ[name]
        return ''

    def _check_available(self) -> None:
        try:
            import floo_sandbox  # noqa: F401
        except ImportError as e:
            raise ValueError(
                'FlooSandbox requires the floo-sandbox package: pip install floo-sandbox'
            ) from e
        if not self._api_key:
            raise ValueError(
                'FlooSandbox requires a Floo API key: pass api_key, set '
                "config['sandbox_floo_api_key'], or set the FLOO_KEY environment variable"
            )

    def _create_context(self) -> dict:
        # The SDK resolves its client from FLOO_API_KEY, so bridge the
        # configured key into the environment before creating anything.
        os.environ.setdefault('FLOO_API_KEY', self._api_key)
        from floo_sandbox import App, Sandbox
        app = App.lookup(self._app_name, create_if_missing=True)
        sandbox = Sandbox.create(app=app, timeout=self._timeout)
        sandbox.filesystem.make_directory(_WORKDIR)
        return {'sandbox': sandbox}

    def _cleanup_context(self, context: dict) -> None:
        sandbox = context.get('sandbox')
        if sandbox is not None:
            try:
                sandbox.terminate()
            except Exception as e:
                LOG.warning(f'FlooSandbox: failed to terminate sandbox: {e}')

    def _process_input_files(self, input_files: List[str], context: dict) -> None:
        sandbox = context['sandbox']
        for f in input_files:
            sandbox.filesystem.copy_from_local(f, posixpath.join(_WORKDIR, os.path.basename(f)))

    def _process_project_dir(self, context: dict) -> None:
        sandbox = context['sandbox']
        for abs_path, rel_path in self._collect_project_py_files():
            sandbox.filesystem.copy_from_local(abs_path, posixpath.join(_WORKDIR, rel_path))

    def _process_output_files(self, result: _SandboxResult, output_files: List[str],
                              context: dict) -> List[str]:
        self._ensure_output_dir()
        sandbox = context['sandbox']
        collected = []
        for name in output_files:
            dst = os.path.join(self._output_dir_path, name)
            try:
                sandbox.filesystem.copy_to_local(posixpath.join(_WORKDIR, name), dst)
                collected.append(dst)
            except Exception as e:
                LOG.warning(f'FlooSandbox: requested output file {name!r} not collected: {e}')
        return collected

    def _execute(self, code: str, language: str, context: dict,
                 output_files: Optional[List[str]] = None) -> _SandboxResult:
        sandbox = context['sandbox']
        try:
            if language == 'bash':
                script_name, runner = '_script.sh', 'bash'
            else:
                script_name, runner = '_script.py', 'python'
            script_path = posixpath.join(_WORKDIR, script_name)
            sandbox.filesystem.write_text(code, script_path)
            process = sandbox.exec(runner, script_path, workdir=_WORKDIR,
                                   timeout=self._run_timeout)
            returncode = process.wait()
            return _SandboxResult(
                success=(returncode == 0),
                stdout=process.stdout.read(),
                stderr=process.stderr.read(),
                returncode=returncode,
            )
        except Exception as e:
            return _SandboxResult(success=False, error_message=str(e))
