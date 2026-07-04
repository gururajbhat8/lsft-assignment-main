# Agent Workflow Diagram

Below is the LangGraph deterministic state machine architecture used to perfectly solve the assignment while handling all adversarial edge cases.

```mermaid
flowchart TD
    %% Styling
    classDef input fill:#e8f4f8,stroke:#2980b9,stroke-width:2px,color:#2c3e50
    classDef llm fill:#d7bde2,stroke:#8e44ad,stroke-width:2px,color:#2c3e50
    classDef logic fill:#fdebd0,stroke:#f39c12,stroke-width:2px,color:#2c3e50
    classDef action fill:#d5f5e3,stroke:#27ae60,stroke-width:2px,color:#2c3e50
    classDef api fill:#fccecb,stroke:#c0392b,stroke-width:2px,color:#2c3e50
    classDef stop fill:#e5e7e9,stroke:#7f8c8d,stroke-width:2px,color:#2c3e50

    Prompt["User Prompt<br/>(e.g., 'Optimise my model with $500k')"]:::input --> Init["initialize_state()"]:::logic
    
    subgraph LangGraph [LangGraph Deterministic State Machine]
        Init --> Router["🧠 LLM Router Node<br/>(Groq Llama-3.3-70b)"]:::llm
        
        Router -- "Extracts Intent, Budget, Constraints" --> Cop{"🚦 Traffic Cop<br/>(route_intent)"}:::logic
        
        %% Adversarial Edge Cases
        Cop -- "Missing Budget OR<br/>Ambiguous Metric" --> AskUser["⚠️ Abort: Ask User for Clarification"]:::stop
        Cop -- "Fake/Invalid Model ID" --> Fail["❌ Fail: Invalid Model"]:::stop
        
        %% Valid Intents
        Cop -- "intent = forecast" --> Forecast["⚙️ Forecast Node"]:::action
        Cop -- "intent = optimise" --> Optimise["⚙️ Optimise Node"]:::action
        Cop -- "intent = target_budget" --> Target["⚙️ Target Budget Node"]:::action
        Cop -- "intent = compare" --> Compare["⚙️ Compare Node"]:::action
        Cop -- "intent = list_models" --> List["⚙️ List Models Node"]:::action
        
        %% API Execution Layer
        Forecast -.-> Wrapper
        Optimise -.-> Wrapper
        Target -.-> Wrapper
        Compare -.-> Wrapper
        List -.-> Wrapper
        
        subgraph Tool Execution
            Wrapper["🛡️ SlimTools Interceptor<br/>(Strips junk metadata)"]:::api -.-> API["Mock APIs (tools.py)"]:::api
        end
    end
    
    AskUser --> Final["Output Answer & Tool Trace"]:::input
    Fail --> Final
    Forecast --> Final
    Optimise --> Final
    Target --> Final
    Compare --> Final
    List --> Final
```
