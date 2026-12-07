from typing import TYPE_CHECKING, Optional, Any
from langchain_core.language_models.chat_models import BaseChatModel
from typing import List, Dict
from asyncpg import Pool
from app.LLM.memory import Memory
from app.Connectors.Composio.agent_tools import build_connector_tools
from app.Types.agent_types import SystemInfo, AuraConfig
from app.Tools.supervisor import SupervisorTool
from app.Tools.interaction import InteractionTool
from app.Tools.deep_research import DeepResearchTool
from app.Tools.web_search import WebSearchTool
from app.Tools.web_scraper import WebScraperTool
from app.Tools.ask import AskTool
from app.Tools.complete import CompleteTool
from app.Tools.create_file import CreateFileTool
from app.Tools.delete_file import DeleteFileTool
from app.Tools.edit_file import EditFileTool
from app.Tools.insert_str import InsertStrTool
from app.Tools.rewrite_file import RewriteFileTool
from app.Tools.str_replace import StrReplaceTool
from app.Tools.patch import PatchTool
from app.Tools.execute_command import ExecuteCommandTool
from app.Tools.grep import GrepTool
from app.Tools.ls import LSTool
from app.Tools.glob import GlobTool
from app.Tools.ask_user import AskUserTool
from app.Tools.read_skill import ReadSkillTool
from app.Tools.get_app_context import GetAppContextTool
from app.Tools.read_file import ReadFileTool
from app.Tools.screenshot import ScreenshotTool
from app.Tools.browser_navigate import BrowserNavigateTool
from app.Tools.browser_snapshot import BrowserSnapshotTool
from app.Tools.browser_click import BrowserClickTool
from app.Tools.browser_type import BrowserTypeTool
from app.Tools.browser_scroll import BrowserScrollTool
from app.Tools.browser_back import BrowserBackTool
from app.Tools.browser_press import BrowserPressTool
from app.Tools.browser_get_images import BrowserGetImagesTool
from app.Tools.browser_vision import BrowserVisionTool
from app.Tools.browser_console import BrowserConsoleTool
from app.Tools.create_memory import CreateMemoryTool
from app.Tools.memory_update import MemoryUpdateTool
from app.Tools.read_memory import ReadMemoryTool
from app.Tools.computer_use import ComputerUseTool
from app.Tools.guide_me import GuideMeTool
from app.Tools.worker_agent import WorkerAgentTool

if TYPE_CHECKING:
    from app.Agents.supervisor import SupervisorAgent

class Tools():
    """
    This class encapsulates tool setup logic and exposes them in a format compatible
    with LangChain's tool interface.
    """
    def __init__(self, llm: BaseChatModel, memory: Memory, task_id: str, chat_id: str, system_info: Optional[SystemInfo] = None, aura_config: Optional[AuraConfig] = None, history: Optional[List[Dict]] = None, llm_provider: Optional[str] = None, dbpool: Optional[Pool] = None, user_id: Optional[str] = None, rate_limit_loop: Optional[Any] = None, credential_source: str = "platform", openai_api_mode: Optional[str] = None, reasoning_effort: Optional[str] = None, attached_files: Optional[List[Dict]] = None, attached_images: Optional[List[Dict]] = None, screenshot: Optional[Any] = None, max_tokens: int = 128000):
        """
        Initializes the Tools manager with an LLM and memory.

        Input:
        - llm: A language model instance that tools will use for reasoning and output generation.
        - memory: A memory object to store contextual conversation history or state.
        - task_id: A unique identifier for a task.
        - chat_id: A unique identifier for a chat.
        - llm_provider: The provider of the LLM (anthropic, openai, gemini, etc.)
        Sets up individual tools like the SupervisorTool internally.
        """
        self.memory = memory
        self.llm = llm
        self.task_id = task_id
        self.chat_id = chat_id
        self.system_info = system_info
        self.aura_config = aura_config
        self.history = list(history or [])
        self.llm_provider = llm_provider
        self.dbpool = dbpool
        self.user_id = user_id
        self.rate_limit_loop = rate_limit_loop
        self.credential_source = credential_source
        self.openai_api_mode = openai_api_mode
        self.reasoning_effort = reasoning_effort
        self.attached_files = list(attached_files or [])
        self.attached_images = list(attached_images or [])
        self.screenshot = screenshot
        self.max_tokens = max_tokens
        self.connector_tools = build_connector_tools(user_id)

         # Import at runtime to break the cycle
        from app.Agents.supervisor import SupervisorAgent
        self.supervisor_agent: "SupervisorAgent" = SupervisorAgent(llm=self.llm, memory=self.memory, tools=self, task_id=self.task_id, chat_id=self.chat_id, aura_config=self.aura_config, history=self.history, llm_provider=self.llm_provider, dbpool=self.dbpool, user_id=self.user_id, rate_limit_loop=self.rate_limit_loop, credential_source=self.credential_source)

        self.supervisor_tool = SupervisorTool(supervisor_agent=self.supervisor_agent, llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id, system_info=self.system_info)
        self.interaction_tool = InteractionTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.deep_research_tool = DeepResearchTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.web_search_tool = WebSearchTool(memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.web_scraping_tool = WebScraperTool(memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.ask_tool = AskTool(memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.complete_tool = CompleteTool(memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.create_file_tool = CreateFileTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.delete_file_tool = DeleteFileTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.insert_str_tool = InsertStrTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.edit_file_tool = EditFileTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.rewrite_file_tool = RewriteFileTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.str_replace_tool = StrReplaceTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.patch_tool = PatchTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.execute_command_tool = ExecuteCommandTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.grep_tool = GrepTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.ls_tool = LSTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.glob_tool = GlobTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.ask_user_tool = AskUserTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.read_skill_tool = ReadSkillTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.get_app_context_tool = GetAppContextTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.read_file_tool = ReadFileTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id, llm_provider=self.llm_provider)
        self.screenshot_tool = ScreenshotTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id, llm_provider=self.llm_provider)
        self.browser_navigate_tool = BrowserNavigateTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_snapshot_tool = BrowserSnapshotTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_click_tool = BrowserClickTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_type_tool = BrowserTypeTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_scroll_tool = BrowserScrollTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_back_tool = BrowserBackTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_press_tool = BrowserPressTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_get_images_tool = BrowserGetImagesTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_vision_tool = BrowserVisionTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.browser_console_tool = BrowserConsoleTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.create_memory_tool = CreateMemoryTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.memory_update_tool = MemoryUpdateTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.read_memory_tool = ReadMemoryTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.computer_use_tool = ComputerUseTool(llm=self.llm, memory=self.memory, task_id=self.task_id, chat_id=self.chat_id)
        self.guide_me_tool = GuideMeTool(task_id=self.task_id, chat_id=self.chat_id, memory=self.memory)
        self.worker_agent_tool = WorkerAgentTool(
            llm=self.llm,
            tools=self,
            memory=self.memory,
            task_id=self.task_id,
            chat_id=self.chat_id,
            system_info=self.system_info,
            aura_config=self.aura_config,
            history=self.history,
            llm_provider=self.llm_provider,
            dbpool=self.dbpool,
            user_id=self.user_id,
            rate_limit_loop=self.rate_limit_loop,
            credential_source=self.credential_source,
            openai_api_mode=self.openai_api_mode,
            reasoning_effort=self.reasoning_effort,
            attached_files=self.attached_files,
            attached_images=self.attached_images,
            screenshot=self.screenshot,
            max_tokens=self.max_tokens,
        )

    
    def get_agent_tools(self):
        """
        Returns a list of initialized tools formatted as LangChain-compatible Tool instances.
        It provides all the Tools that can be accessed by main agent

        Return: List[Tool] (Tool->langchain tool)
        """

        tools = [
            self.supervisor_tool.to_tool()
        ]
        return tools

    def get_conversation_tools(self, *, guide_me_supported: bool = False):
        """Return the small, safe tool set exposed to conversational Aura.

        This layer can answer directly or perform short read-only lookups. Any
        mutation or multi-step execution must cross the explicit worker_agent
        delegation boundary.
        """

        tools = [
            self.web_search_tool.to_tool(),
            self.grep_tool.to_tool(),
            self.ls_tool.to_tool(),
            self.glob_tool.to_tool(),
            self.get_app_context_tool.to_tool(),
            self.read_file_tool.to_tool(),
            self.screenshot_tool.to_tool(),
            self.browser_navigate_tool.to_tool(),
            self.browser_snapshot_tool.to_tool(),
            self.browser_get_images_tool.to_tool(),
            self.browser_vision_tool.to_tool(),
            self.read_memory_tool.to_tool(),
            self.worker_agent_tool.to_tool(),
        ]
        if guide_me_supported:
            tools.append(self.guide_me_tool.to_tool())
        return tools

    def get_worker_tools(self):
        """Return all execution tools available to the delegated worker.

        worker_agent is intentionally absent to prevent recursive delegation.
        """

        return self.get_supervisor_tools()
    
    def get_supervisor_tools(self):
        """
        Returns a list of initialized tools formatted as LangChain-compatible Tool instances.
        It provides all the Tools that can be accessed by superviosr agent

        Return: List[Tool] (Tool->langchain tool)
        """
        tools = [
                #  self.interaction_tool.to_tool(),
                #  self.deep_research_tool.to_tool(),
                 self.web_search_tool.to_tool(),
                #  self.web_scraping_tool.to_tool(),
                 self.create_file_tool.to_tool(),
                 self.delete_file_tool.to_tool(),
                 self.edit_file_tool.to_tool(),
                 self.insert_str_tool.to_tool(),
                 self.rewrite_file_tool.to_tool(),
                 self.str_replace_tool.to_tool(),
                 self.patch_tool.to_tool(),
                 self.execute_command_tool.to_tool(),
                 self.grep_tool.to_tool(),
                 self.ls_tool.to_tool(),
                 self.glob_tool.to_tool(),
                 self.ask_user_tool.to_tool(),
                 self.read_skill_tool.to_tool(),
                 self.get_app_context_tool.to_tool(),
                 self.read_file_tool.to_tool(),
                 self.screenshot_tool.to_tool(),
                 self.browser_navigate_tool.to_tool(),
                 self.browser_snapshot_tool.to_tool(),
                 self.browser_click_tool.to_tool(),
                 self.browser_type_tool.to_tool(),
                 self.browser_scroll_tool.to_tool(),
                 self.browser_back_tool.to_tool(),
                 self.browser_press_tool.to_tool(),
                 self.browser_get_images_tool.to_tool(),
                 self.browser_vision_tool.to_tool(),
                 self.browser_console_tool.to_tool(),
                 self.create_memory_tool.to_tool(),
                 self.memory_update_tool.to_tool(),
                 self.read_memory_tool.to_tool(),
                 self.computer_use_tool.to_tool()
                ]
        return tools + self.connector_tools
