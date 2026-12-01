"""MCP protocol verification script.

Connects a real MCP client to the mcp-math-tools server via stdio transport,
verifies tool discovery and invokes each of the three tools through the MCP
protocol.  No mathematical functions are called directly.
"""
import io
import sys

# Force UTF-8 stdout so Unicode symbols work on Windows cp1252 consoles.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import asyncio
import json
import os

from mcp import stdio_client
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters


# Resolve the installed console-script entry point so the server process
# does not share sys.modules with the client process.
_venv_scripts = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".venv", "Scripts", "mcp-math-tools.exe",
)
SERVER_CMD = StdioServerParameters(
    command=_venv_scripts,
    args=[],
)

PASS = "[PASS]"
FAIL = "[FAIL]"


def _ok(label: str) -> None:
    print(f"  {PASS}  {label}")


def _fail(label: str) -> None:
    print(f"  {FAIL}  {label}")
    raise AssertionError(label)


async def run_verification() -> None:
    print("\n=== MCP Protocol Verification ===\n")

    async with stdio_client(SERVER_CMD) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            _ok("MCP connection and handshake succeeded")

            # ── 1. Tool discovery ─────────────────────────────────────────
            print("\n[1] Tool Discovery")
            tools_result = await session.list_tools()
            tool_names = {t.name for t in tools_result.tools}
            expected_names = {"solve_quadratic", "solve_eigenvalues", "multiply_matrices"}

            if tool_names == expected_names:
                _ok(f"Exactly 3 tools discovered: {sorted(tool_names)}")
            else:
                _fail(f"Unexpected tools: got {tool_names}, expected {expected_names}")

            # ── 2. Schema inspection ──────────────────────────────────────
            print("\n[2] Tool Schemas")
            for tool in tools_result.tools:
                schema = tool.input_schema
                props = schema.get("properties", {}) if schema else {}
                _ok(f"{tool.name!r} schema properties: {list(props.keys())}")

            # ── 3. solve_quadratic (a=1, b=-5, c=6 → roots 3 and 2) ──────
            print("\n[3] solve_quadratic via MCP")
            r = await session.call_tool(
                "solve_quadratic",
                arguments={"a": 1, "b": -5, "c": 6},
            )
            content = r.content
            payload = json.loads(content[0].text) if content else {}
            discriminant = payload.get("discriminant")
            root_type = payload.get("root_type")
            roots = payload.get("roots", [])

            if discriminant is not None and abs(discriminant - 1.0) < 1e-7:
                _ok(f"discriminant = {discriminant}")
            else:
                _fail(f"discriminant wrong: {discriminant}")

            if root_type == "two_distinct_real_roots":
                _ok(f"root_type = {root_type!r}")
            else:
                _fail(f"root_type wrong: {root_type!r}")

            real_roots = sorted([complex(x).real for x in roots])
            if abs(real_roots[0] - 2.0) < 1e-7 and abs(real_roots[1] - 3.0) < 1e-7:
                _ok(f"roots = {real_roots}")
            else:
                _fail(f"roots wrong: {real_roots}")

            # ── 4. multiply_matrices ──────────────────────────────────────
            print("\n[4] multiply_matrices via MCP")
            r = await session.call_tool(
                "multiply_matrices",
                arguments={
                    "matrix_a": [[1, 2], [3, 4]],
                    "matrix_b": [[5, 6], [7, 8]],
                },
            )
            content = r.content
            payload = json.loads(content[0].text) if content else {}
            result_matrix = payload.get("result", [])
            shape = payload.get("shape", [])

            expected = [[19, 22], [43, 50]]
            flat_ok = all(
                abs(result_matrix[i][j] - expected[i][j]) < 1e-7
                for i in range(2)
                for j in range(2)
            )
            if flat_ok:
                _ok(f"result = {result_matrix}")
            else:
                _fail(f"result wrong: {result_matrix}")

            if shape == [2, 2]:
                _ok(f"shape = {shape}")
            else:
                _fail(f"shape wrong: {shape}")

            # ── 5. solve_eigenvalues (diagonal [[2,0],[0,3]]) ─────────────
            print("\n[5] solve_eigenvalues via MCP")
            r = await session.call_tool(
                "solve_eigenvalues",
                arguments={"matrix": [[2.0, 0.0], [0.0, 3.0]]},
            )
            content = r.content
            payload = json.loads(content[0].text) if content else {}
            eigenvalues = payload.get("eigenvalues", [])
            eigenvectors = payload.get("eigenvectors")

            ev_real = sorted([complex(v).real for v in eigenvalues])
            if abs(ev_real[0] - 2.0) < 1e-7 and abs(ev_real[1] - 3.0) < 1e-7:
                _ok(f"eigenvalues = {ev_real}")
            else:
                _fail(f"eigenvalues wrong: {ev_real}")

            if eigenvectors is not None:
                _ok("eigenvectors returned")
            else:
                _fail("eigenvectors missing from response")

            # ── 6. Error propagation (a=0 is invalid for quadratic) ───────
            print("\n[6] Error propagation via MCP (a=0, invalid)")
            r = await session.call_tool(
                "solve_quadratic",
                arguments={"a": 0, "b": 2, "c": 3},
            )
            if r.is_error:
                _ok(f"Tool returned is_error=True as expected")
            else:
                # Some SDK versions surface the error as text content
                text = r.content[0].text if r.content else ""
                if "error" in text.lower() or "valueerror" in text.lower():
                    _ok(f"Tool error surfaced in content: {text[:80]}")
                else:
                    _fail(f"Expected an error response but got: {text[:120]}")

    print("\n=== All verifications passed ===\n")


if __name__ == "__main__":
    asyncio.run(run_verification())
