import os
import argparse
import asyncio
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.gemini import Gemini
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

async def run_agent(query: str, mcp_server_url: str, model: str) -> str:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable not set")
    
    mcp_client = BasicMCPClient(mcp_server_url)
    mcp_tool_spec = McpToolSpec(client=mcp_client)
    tools = await mcp_tool_spec.to_tool_list_async()
    
    llm = Gemini(model=model, api_key=api_key)
    
    agent = FunctionAgent(
        tools=tools,
        llm=llm,
        system_prompt="You are a helpful assistant with access to various tools.",
    )
    
    response = await agent.run(query)
    
    return str(response)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LlamaIndex agent with MCP integration"
    )
    parser.add_argument(
        "-q", "--query",
        type=str,
        help="Query to send to the agent"
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Gemini model to use (default: gemini-2.5-flash)"
    )
    parser.add_argument(
        "--mcp-server",
        type=str,
        required=True,
        help="MCP server URL (e.g., http://127.0.0.1:8000/sse)"
    )
    return parser.parse_args()


def cli_main():
    load_dotenv()
    
    args = parse_arguments()
    
    query = args.query if args.query else input("Enter your query: ")
    
    response = asyncio.run(run_agent(query, args.mcp_server, args.model))
    
    print("\nAgent Response:")
    print(response)