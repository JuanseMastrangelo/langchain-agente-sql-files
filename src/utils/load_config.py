
import os
from dotenv import load_dotenv
import yaml
from pyprojroot import here
import shutil
from openai import OpenAI
from langchain_openai import ChatOpenAI

print("Environment variables are loaded:", load_dotenv())


class LoadConfig:
    def __init__(self) -> None:
        with open(here("configs/app_config.yml")) as cfg:
            app_config = yaml.load(cfg, Loader=yaml.FullLoader)

        self.load_directories(app_config=app_config)
        self.load_llm_configs(app_config=app_config)
        self.load_openai_models()
        self.load_langsmith_config()

        # Un comment the code below if you want to clean up the upload csv SQL DB on every fresh run of the chatbot. (if it exists)
        # self.remove_directory(self.uploaded_files_sqldb_directory)

    def load_directories(self, app_config):
        self.stored_csv_xlsx_directory = here(
            app_config["directories"]["stored_csv_xlsx_directory"])
        
        # PostgreSQL connection parameters
        self.postgres_host = os.getenv("POSTGRES_HOST", "localhost")
        self.postgres_port = os.getenv("POSTGRES_PORT", "5432")
        self.postgres_db = os.getenv("POSTGRES_DB", "your_database_name")
        self.postgres_user = os.getenv("POSTGRES_USER", "your_username")
        self.postgres_password = os.getenv("POSTGRES_PASSWORD", "your_password")
        
        # PostgreSQL connection string
        self.postgres_connection_string = f"postgresql://{self.postgres_user}:{self.postgres_password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"

    def load_llm_configs(self, app_config):
        self.load_qdrant_config()
        self.model_name = os.getenv("gpt_deployment_name")
        self.sql_agent_system_prompt = app_config["llm_config"]["sql_agent_system_prompt"]
        self.temperature = app_config["llm_config"]["temperature"]
        self.embedding_model_name = os.getenv("embed_deployment_name")

    def load_openai_models(self):
        openai_api_key = os.environ["OPENAI_API_KEY"]
        # This will be used for the GPT and embedding models
        self.openai_client = OpenAI(
            api_key=openai_api_key
        )
        self.langchain_llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            openai_api_key=openai_api_key
        )

    def load_langsmith_config(self):
        """Load LangSmith configuration for logging and tracing."""
        # LangSmith configuration
        self.langsmith_api_key = os.getenv("LANGSMITH_API_KEY", "")
        self.langsmith_project = os.getenv("LANGSMITH_PROJECT", "hybrid-qa-agent")
        self.langsmith_endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
        
        # Set LangSmith environment variables
        if self.langsmith_api_key:
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = self.langsmith_project
        os.environ["LANGCHAIN_ENDPOINT"] = self.langsmith_endpoint

    def load_qdrant_config(self):
        """Load Qdrant configuration from environment variables."""
        qdrant_host_raw = os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port = os.getenv("QDRANT_PORT", "80")  # Puerto por defecto 80 para Coolify
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY", "")
        self.qdrant_collection_name = os.getenv("QDRANT_COLLECTION_NAME", "default_collection")
        
        # Limpiar el host (remover http:// si está presente)
        if qdrant_host_raw.startswith("http://"):
            self.qdrant_host = qdrant_host_raw.replace("http://", "")
        elif qdrant_host_raw.startswith("https://"):
            self.qdrant_host = qdrant_host_raw.replace("https://", "")
        else:
            self.qdrant_host = qdrant_host_raw
        
        # Qdrant connection URL
        if self.qdrant_api_key:
            self.qdrant_url = f"http://{self.qdrant_host}:{self.qdrant_port}"
        else:
            self.qdrant_url = f"http://{self.qdrant_host}:{self.qdrant_port}"

    def remove_directory(self, directory_path: str):
        """
        Removes the specified directory.

        Parameters:
            directory_path (str): The path of the directory to be removed.

        Raises:
            OSError: If an error occurs during the directory removal process.

        Returns:
            None
        """
        if os.path.exists(directory_path):
            try:
                shutil.rmtree(directory_path)
                print(
                    f"The directory '{directory_path}' has been successfully removed.")
            except OSError as e:
                print(f"Error: {e}")
        else:
            print(f"The directory '{directory_path}' does not exist.")
