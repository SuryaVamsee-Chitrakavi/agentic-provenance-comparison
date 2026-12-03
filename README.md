# Comparing Agentic Provenance Systems

## Runtime, Stability, Storage, and Workload Sensitivity

**Authors:** Surya Chitrakavi and Keith Bateman

**Institution:** Illinois Institute of Technology

**Course:** CS 595 - Scalable Computing for AI

**Semester:** Fall 2026

## 1. Research Overview

This project investigates the computational cost,
execution stability, storage footprint, and provenance
representations of agentic LLM workflows.

The objective is to understand how provenance systems
affect agent execution and determine how different
provenance representations can support problem-specific
system selection.

## 2. Evaluated Systems

| System | Provenance Representation |
|---|---|
| Baseline | No additional provenance instrumentation |
| FlowCept / PROV-AGENT | Activity and event provenance |
| Langfuse | Hierarchical execution traces |
| LangGraph | State and checkpoint provenance |
| AgentOps | Session-oriented agent observability |
| Arize Phoenix | OpenInference and OpenTelemetry spans |

## 3. Research Questions

- RQ1: What runtime overhead does each system introduce?
- RQ2: How stable are execution runtimes across repeated runs?
- RQ3: How does local artifact size differ across systems?
- RQ4: How transferable are performance rankings across experimental conditions?
- RQ5: What explains the unusually high AgentOps Qwen Run 1 runtime?
- RQ6: How should provenance representation and resource costs influence system selection?

## 4. Experimental Workload

The common agentic workflow consists of:

1. List project files.
2. Read Python source code.
3. Read the README.
4. Execute the pytest test suite.
5. Perform LLM-based analysis.

Each main comparison run contains four tool calls
and one LLM invocation.

The models evaluated are:

- Qwen 2.5 Coder 3B
- Llama 3.2 3B

Both models were executed locally through Ollama.

## 5. Repository Structure

```text
agentic-provenance-comparison/
├── README.md
├── .gitignore
├── quickstart.py
├── test_qwen_provenance.py
├── scripts/
├── results/
├── requirements/
│   ├── venv.txt
│   ├── agentops_env.txt
│   ├── langgraph_env.txt
│   └── phoenix_env.txt
├── week4/
│   ├── scripts/
│   ├── workload/
│   ├── results/
│   └── final_experiment_backup/
├── week4_backup/
├── week4_investigation/
│   ├── scripts/
│   ├── results/
│   ├── final_runs/
│   └── logs/
└── docs/
```

The original experimental directory structure is
preserved to maintain traceability and reduce
relative-path compatibility issues.

## 6. Main Implementation Files

| System | Script |
|---|---|
| Baseline | week4/scripts/baseline_agent.py |
| FlowCept | week4/scripts/flowcept_agent.py |
| Langfuse | week4/scripts/langfuse_agent.py |
| LangGraph | week4/scripts/langgraph_agent.py |
| AgentOps | week4/scripts/agentops_llama_agent.py |
| Arize Phoenix | week4/scripts/phoenix_llama_agent.py |

## 7. Environment Setup

Prerequisites:

- Linux or WSL Ubuntu
- Python
- Git
- Ollama
- Appropriate provenance service configurations

Install the required models:

```bash
ollama pull qwen2.5-coder:3b
ollama pull llama3.2:3b
```

Separate dependency snapshots are available under
the requirements directory.

Example environment setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/venv.txt
```

Framework-specific environments should be created
using their corresponding dependency snapshots.

External service credentials must be supplied locally
through the appropriate configuration mechanisms.

The dependency snapshots reflect the retained
experimental environments. Installation and execution
on a fresh machine require additional verification.

## 8. Controlled V2 Methodology

The Controlled V2 protocol was introduced to improve
measurement consistency and address anomalies in the
original runtime comparison.

The measured interval includes:

- Framework setup
- Workload execution
- Provenance finalization

Model warm-up is performed before the measured interval.

The protocol also retains run identifiers, validation
results, model information, and component-level timing
where available.

## 9. Experimental Results

### Qwen - Original Methodology

| System | Mean Runtime (s) | Overhead |
|---|---:|---:|
| Baseline | 15.956 | 0.00% |
| FlowCept | 39.402 | 146.94% |
| Langfuse | 49.879 | 212.60% |
| LangGraph | 52.715 | 230.38% |
| AgentOps | 23.697 | 48.52% |
| Phoenix | 28.438 | 78.23% |

### Llama - Controlled V2

| System | Mean Runtime (s) | Overhead |
|---|---:|---:|
| Baseline | 9.111 | 0.0% |
| FlowCept | 14.414 | 58.2% |
| Langfuse | 11.075 | 21.6% |
| LangGraph | 9.442 | 3.6% |
| AgentOps | 23.433 | 157.2% |
| Phoenix | 19.555 | 114.6% |

### Llama - Local JSON Artifact Size

| System | Mean Size (Bytes) |
|---|---:|
| Baseline | 1068.7 |
| FlowCept | 949.0 |
| Langfuse | 957.7 |
| LangGraph | 9336.7 |
| AgentOps | 1066.0 |
| Phoenix | 1016.0 |

## 10. Diagnostic Investigations

The project includes investigations of:

- Negative runtime overhead estimates.
- Baseline execution variability.
- Controlled timing boundaries.
- AgentOps Qwen Run 1 inconsistency.
- Cold versus warm Ollama execution.
- Prompt evaluation and token generation.
- Component-level timing.
- Randomized execution comparisons.

Historical records and subsequent diagnostic results
are retained separately to preserve experimental context.

## 11. Key Findings

1. Runtime and local artifact size should be evaluated
   as separate dimensions.

2. Performance rankings vary across experimental
   conditions.

3. Controlled timing boundaries improve the
   interpretability of overhead measurements.

4. Model inference variability can substantially
   influence observed end-to-end runtime.

5. Provenance representation determines the types
   of application problems that can be investigated.

6. Provenance system selection should prioritize
   required evidence before optimizing resource costs.

## 12. Problem-Oriented System Selection

| Application Requirement | Candidate |
|---|---|
| Data lineage | FlowCept / PROV-AGENT |
| State inspection | LangGraph |
| Conditional workflow recovery | LangGraph with persistent storage |
| Model and tool latency attribution | Langfuse or Phoenix |
| Agent interaction analysis | AgentOps |
| Standardized telemetry | Arize Phoenix |

These recommendations are qualitative and depend on
the actual instrumentation and information captured.

A suitable provenance system should provide the
required evidence within acceptable runtime,
storage, and stability constraints.

## 13. Limitations

- Three repetitions per main comparison condition.
- Non-paired experimental design.
- Local JSON size does not represent total storage.
- Different timing protocols across model conditions.
- Historical AgentOps artifact inconsistencies.
- Field-level provenance completeness was not fully audited.
- Durable workflow recovery was not independently tested.

## 14. Research Paper

Comparing Agentic Provenance Systems:
Runtime, Stability, Storage, and Workload Sensitivity.

Authors: Surya Chitrakavi and Keith Bateman.

## 15. Citation

```bibtex
@unpublished{chitrakavi2026provenance,
  title={Comparing Agentic Provenance Systems:
         Runtime, Stability, Storage,
         and Workload Sensitivity},
  author={Chitrakavi, Surya and Bateman, Keith},
  year={2026},
  note={CS 595 Research Project,
        Illinois Institute of Technology}
}
```


## 16. Running the Experiments

Use the appropriate Python environment and configure
any required external provenance services before execution.

### Baseline

```bash
MODEL=llama3.2:3b RUN_ID=9001 python week4/scripts/baseline_agent.py
```

### FlowCept

```bash
MODEL=llama3.2:3b RUN_ID=9001 python week4/scripts/flowcept_agent.py
```

### Langfuse

```bash
MODEL=llama3.2:3b RUN_ID=9001 python week4/scripts/langfuse_agent.py
```

### LangGraph

```bash
MODEL=llama3.2:3b RUN_ID=9001 python week4/scripts/langgraph_agent.py
```

### AgentOps

```bash
MODEL=llama3.2:3b RUN_ID=9001 python week4/scripts/agentops_llama_agent.py
```

### Arize Phoenix

```bash
MODEL=llama3.2:3b RUN_ID=9001 python week4/scripts/phoenix_llama_agent.py
```

For Qwen experiments, set MODEL=qwen2.5-coder:3b.

Use unique run identifiers to avoid overwriting
historical experimental results.

These are example invocations based on the retained
script interfaces. Fresh-install reproduction has
not been independently validated.

## 17. Historical Implementations

Backup directories contain earlier implementations
and diagnostic scripts for experimental traceability.
Some archived scripts represent incomplete or failed
development attempts and are not intended for execution.

