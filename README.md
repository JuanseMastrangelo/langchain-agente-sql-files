# Hybrid Q&A Agent with LangGraph

This application has been **refactored** to use **LangGraph** and **LangSmith** for building a sophisticated hybrid Q&A agent that combines PostgreSQL database queries with Qdrant vector search.

## 🚀 What's New

- **LangGraph Integration**: Now uses LangGraph for orchestrated multi-step reasoning workflows
- **LangSmith Logging**: Comprehensive logging and tracing of agent interactions
- **Simplified Architecture**: Cleaner, more maintainable codebase
- **Enhanced Performance**: Better error handling and workflow management

## 📖 Documentation

For detailed documentation, setup instructions, and usage examples, see:

**[📋 README_LANGGRAPH.md](README_LANGGRAPH.md)**

## 🏗️ Architecture Overview

The application uses a **LangGraph workflow** with these components:

1. **Question Analysis**: Determines required data sources
2. **Database Query**: PostgreSQL queries using LangChain SQL agent
3. **Document Search**: Qdrant vector search for relevant documents
4. **Answer Generation**: Intelligent combination of both sources

## 🚀 Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**:
   ```bash
   cp .env.template .env
   # Edit .env with your configuration
   ```

3. **Run the application**:
   ```bash
   cd src
   python app.py
   ```

4. **Test the agent**:
   ```bash
   python test_langgraph_agent.py
   ```

## 🔧 Key Features

- ✅ **LangGraph Workflows**: Orchestrated multi-step reasoning
- ✅ **LangSmith Integration**: Comprehensive logging and monitoring
- ✅ **Hybrid Search**: PostgreSQL + Qdrant combination
- ✅ **Smart Analysis**: Automatic question type detection
- ✅ **Modern UI**: Clean Gradio interface
- ✅ **Error Handling**: Robust error management

## 📊 Monitoring

With LangSmith integration, you can monitor:
- Agent performance in real-time
- Execution flows through the LangGraph workflow
- Response quality and debugging information

## 🔄 Migration from Previous Version

If you're migrating from the previous version:

1. **Update dependencies**: The requirements.txt has been updated
2. **Environment variables**: Some new variables have been added (see .env.template)
3. **Configuration**: The app_config.yml has been simplified
4. **API**: The core functionality remains the same, but now uses LangGraph

## 📞 Support

- 📖 **Documentation**: [README_LANGGRAPH.md](README_LANGGRAPH.md)
- 🐛 **Issues**: Create an issue in the repository
- 📊 **Monitoring**: Check LangSmith dashboard for detailed logs

---

**Note**: This is a refactored version focusing on LangGraph and LangSmith integration while maintaining the core Qdrant + PostgreSQL functionality.