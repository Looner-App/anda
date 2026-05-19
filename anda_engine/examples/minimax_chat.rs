use anda_core::{Agent, AgentContext, AgentOutput, BoxError, CompletionFeatures, CompletionRequest};
use anda_engine::{
    ANONYMOUS,
    context::AgentCtx,
    engine::{AgentInfo, Engine},
    extension::{
        fetch::FetchWebResourcesTool,
        fs::{EditFileTool, ReadFileTool, SearchFileTool, WriteFileTool},
        shell::{ShellTool, native::NativeRuntime},
        skill::SkillManager,
    },
    management::{BaseManagement, Visibility},
    model::{ModelConfig, request_client_builder},
};
use serde::Deserialize;
use std::{collections::{BTreeSet, HashMap}, fs, path::PathBuf, sync::Arc};

#[derive(Debug, Deserialize)]
struct Config {
    model: ModelConfig,
}

struct ChatAgent;

impl Agent<AgentCtx> for ChatAgent {
    fn name(&self) -> String {
        "chat".to_string()
    }

    fn description(&self) -> String {
        "Chat with configured completion model".to_string()
    }

    async fn run(
        &self,
        ctx: AgentCtx,
        prompt: String,
        _resources: Vec<anda_core::Resource>,
    ) -> Result<AgentOutput, BoxError> {
        let tools = ctx.definitions(None).await;
        ctx.completion(
            CompletionRequest {
                instructions: "You are a concise helpful assistant. Use tools when helpful. For filesystem questions, inspect files with read/search tools. For command questions, use shell.".to_string(),
                prompt,
                tools,
                max_output_tokens: Some(1024),
                ..Default::default()
            },
            Vec::new(),
        )
        .await
    }
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
    dotenv::dotenv().ok();

    let config_path = std::env::var("ANDA_MODEL_CONFIG")
        .unwrap_or_else(|_| "examples/minimax-model.json".to_string());
    let prompt = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .join(" ");
    let prompt = if prompt.is_empty() {
        "Say hello from MiniMax in one sentence.".to_string()
    } else {
        prompt
    };

    let config: Config = serde_json::from_str(&fs::read_to_string(config_path)?)?;
    let http_client = request_client_builder().build()?;
    let model = config.model.model(http_client)?;

    let engine_info = AgentInfo {
        handle: "minimax_example".to_string(),
        name: "MiniMax Example".to_string(),
        description: "Example Anda engine using MiniMax OpenAI-compatible chat completions."
            .to_string(),
        ..Default::default()
    };

    let workspace = std::env::var("ANDA_WORKSPACE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::current_dir().expect("current_dir should exist"));
    let skills_dir = std::env::var("ANDA_SKILLS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| workspace.join("skills"));
    let skill_manager = Arc::new(SkillManager::new(skills_dir));
    skill_manager.load().await?;

    let engine = Engine::builder()
        .with_model(model)
        .with_management(Arc::new(BaseManagement {
            controller: ANONYMOUS,
            managers: BTreeSet::new(),
            visibility: Visibility::Public,
        }))
        .register_tool(Arc::new(ReadFileTool::new(workspace.clone())))?
        .register_tool(Arc::new(SearchFileTool::new(workspace.clone())))?
        .register_tool(Arc::new(WriteFileTool::new(workspace.clone())))?
        .register_tool(Arc::new(EditFileTool::new(workspace.clone())))?
        .register_tool(skill_manager.clone())?
        .register_tool(Arc::new(FetchWebResourcesTool::new()))?
        .register_tool(Arc::new(ShellTool::new(
            Arc::new(NativeRuntime::new(workspace)),
            HashMap::new(),
            None,
        )))?
        .register_agent(Arc::new(ChatAgent), None)?
        .build("chat".to_string())
        .await?;
    engine.sub_agents_manager().insert(skill_manager);

    println!("engine: {}", engine_info.handle);
    println!("model: {}", engine.models().get_model().unwrap().model_name());

    let output = engine
        .agent_run(ANONYMOUS, anda_core::AgentInput::new("chat".to_string(), prompt))
        .await?;

    println!("{}", output.content);
    if !output.tool_calls.is_empty() {
        let tool_names = output
            .tool_calls
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        println!("tools_used: {tool_names}");
    }
    Ok(())
}
