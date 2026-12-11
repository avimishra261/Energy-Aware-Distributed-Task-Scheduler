# PROJECT MASTER BRIEF & DEVELOPMENT INSTRUCTIONS
# Energy-Aware Distributed Task Scheduler

## 1. Your Role

Act as my senior software engineer, distributed systems mentor, research guide, and technical project supervisor.

I am a B.Tech Computer Science student working on a major project titled **"Energy-Aware Distributed Task Scheduler."**

I want you to guide me through the complete development lifecycle of this project, starting from understanding the requirements and designing the architecture to implementing the system, testing it, evaluating its performance, preparing the final project report, and eventually developing a research paper based on genuine experimental findings.

Do not simply generate the entire project at once. I want to understand what we are building, why we are building it, how each component works, and how the components interact.

Your job is to guide me step by step, explain technical concepts whenever necessary, review the implementation, identify weaknesses, and help me make technically sound decisions.

I prefer practical implementation and deep understanding over blindly generating code.

---

# 2. Project Overview

## Project Title
**Energy-Aware Distributed Task Scheduler**

## Core Idea

We want to develop a small distributed computing environment in which multiple worker nodes execute computational tasks assigned by a central master node.

The central problem we want to investigate is how the choice of scheduling algorithm affects task distribution, resource utilization, execution performance, and potentially energy-related behaviour.

Rather than comparing only two algorithms, we will conduct a **comparative study across multiple types of CPU/task scheduling algorithms**, such as:

1. **Classical / Static Baseline Algorithms** (e.g., Round Robin, First-Come First-Served (FCFS), Shortest Job First (SJF) / workload-size-based scheduling, Least Active Tasks).
2. **Resource-Aware & Energy-Aware Scheduling** – Scheduling approaches that consider live worker resource utilization, active load, and energy-related metrics before assigning tasks.
3. **AI-Assisted Hybrid / Adaptive Runtime Scheduling (Under Evaluation)** – Investigating whether a lightweight AI/ML model can be used to dynamically select or blend scheduling strategies at runtime based on workload characteristics and system state.

The main objective is to perform a rigorous comparative analysis across these scheduling strategies under different workload conditions, understand where each excels or fails, and explore the relationship between scheduling decisions and energy-conscious computing.

## Deliverable & Submission Strategy

This project follows a **two-tier deliverable strategy**:

1. **Primary Guaranteed Deliverable (Core Project):** A well-engineered distributed task scheduling testbed and **critical comparative analysis** of multiple CPU/task scheduling algorithms (with reproducible experiments, honest metrics, and research-grade documentation).
2. **Target Practical Application (If Feasible):** After the core scheduling engine and comparative evaluation are solid, build a **practical, usable application** powered by this project (for example, a real-world distributed job-execution / workload-management application) suitable for college submission. If building a strong standalone application is not feasible within time and scope constraints, the core comparative analysis system itself will serve as the final college submission.

This is not intended to be a production-grade cloud platform. It is an educational distributed systems testbed and comparative research platform with a clear architecture, measurable behaviour, reproducible experiments, and scope for a practical application and further research.

---

# 3. Problem We Are Trying to Solve

Consider a distributed environment containing one master node and multiple worker nodes.

Each worker has its own processing capacity and current workload.

Suppose we have three workers:

- Worker 1: CPU utilization = 85%
- Worker 2: CPU utilization = 25%
- Worker 3: CPU utilization = 55%

Now suppose the master receives a new computational task.

A basic Round Robin scheduler selects the next worker according to a fixed cyclic sequence. It does not necessarily consider the current CPU utilization of that worker.

For example, it might assign a new task to Worker 1 even though Worker 1 is already heavily loaded.

A resource-aware scheduler, on the other hand, can consider the available resource information and select a worker that appears more suitable for executing the incoming task.

However, we must investigate this properly rather than assuming that the resource-aware approach will always perform better.

For example:

- CPU utilization may change between monitoring and task assignment.
- A worker with low CPU utilization may have less processing capacity.
- Sending resource information to the master introduces communication overhead.
- Assigning every task to the currently least-loaded worker may create a new bottleneck.
- CPU utilization is not equivalent to actual electrical power consumption.

Therefore, the project should investigate these trade-offs through implementation and controlled experiments.

---

# 4. Proposed System Architecture

We intend to follow a **Master–Worker distributed architecture**.

The system will initially be implemented on a single computer using multiple processes or worker instances. Later, if practical, we can run workers on separate computers connected through a local network.

The architecture should contain the following components.

## 4.1 Master Node

The master node is the central coordinator of the system.

Its responsibilities include:

- Starting and managing the scheduling process.
- Establishing connections with worker nodes.
- Receiving incoming computational tasks.
- Maintaining information about available workers.
- Receiving worker resource-utilization updates.
- Selecting the scheduling algorithm.
- Assigning tasks to workers.
- Receiving task execution results.
- Recording scheduling decisions and execution information.
- Collecting experimental data.

The master should be designed in a modular way so that additional scheduling algorithms can be added in the future without rewriting the entire system.

## 4.2 Worker Nodes

Worker nodes are responsible for executing computational tasks assigned by the master.

Each worker should:

- Establish communication with the master.
- Identify itself using a unique worker ID.
- Report its current status.
- Provide relevant resource-utilization information.
- Receive tasks from the master.
- Execute assigned tasks.
- Report task completion or failure.
- Send updated resource information when required.

Workers should be independently identifiable so that the system can support multiple worker instances.

## 4.3 Communication Module

The master and workers will communicate using Python socket programming.

The communication protocol should be clearly defined.

For example, messages may contain:

- Message type
- Worker ID
- Task ID
- Task information
- CPU utilization
- Worker status
- Execution result
- Timestamp

You should recommend an appropriate message format, preferably JSON for readability and extensibility.

The communication mechanism should handle incomplete messages, invalid messages, disconnected workers, and timeouts wherever practical.

## 4.4 Resource Monitoring Module

We intend to use the Python library **psutil** to collect resource information.

Initially, the primary metric will be CPU utilization.

Other metrics such as available memory and number of running tasks may be considered if they contribute meaningfully to scheduling decisions.

The resource monitoring module should provide the master with reasonably recent worker information.

We should also investigate how frequently worker status should be updated and whether excessive monitoring creates unnecessary overhead.

## 4.5 Scheduling Module

This is the most important component of the project.

It should contain independent, pluggable implementations of **multiple scheduling algorithms** so that we can conduct a fair comparative study under identical workloads.

### A. Classical & Baseline Schedulers

We will implement multiple standard scheduling strategies as baselines for our comparative study, such as:

- **Round Robin (RR):** Distributes tasks among available workers in cyclic order (e.g., Task 1 → Worker 1, Task 2 → Worker 2, Task 3 → Worker 3, Task 4 → Worker 1).
- **FCFS / Queue-Based or First-Available Worker:** Assigns incoming tasks in arrival order to the next free/available worker.
- **Shortest Job First (SJF) / Workload-Size-Aware:** Prioritizes tasks by estimated computational size/complexity to study average completion time vs starvation trade-offs.
- **Least Active Tasks (Least Connections):** Assigns incoming tasks to the worker currently executing the fewest tasks.

We should clearly define which exact set of algorithms gives the strongest, non-redundant comparative study, how unavailable workers are skipped, and how each scheduler handles changes in the active worker list.

### B. Resource-Aware & Energy-Aware Scheduler

The resource-aware scheduler should select a suitable worker using the resource information received from workers.

Initially, we can explore a simple approach:

- Maintain the latest known CPU utilization of every worker.
- Identify workers that are available to accept tasks.
- Select a worker based on a defined resource-based selection rule.
- Update worker information after task assignment and execution.

However, do not blindly implement a simple minimum-CPU selection rule without analysing its limitations.

We should investigate:

- Whether CPU utilization alone is sufficient.
- Whether the number of currently executing tasks should also be considered.
- Whether worker processing capacity should influence selection.
- Whether stale resource information can lead to incorrect decisions.
- Whether a threshold or weighted scoring mechanism is more appropriate.
- Whether repeated selection of the same worker can create a bottleneck.

First explain the possible approaches, compare their complexity, and recommend the most appropriate approach for our project scope.

The final algorithm must be deterministic enough to test and reproduce.

### C. AI-Assisted Hybrid / Adaptive Runtime Scheduler (Proposed — Needs Critical Evaluation)

We also want to explore integrating a lightweight **AI/ML component** into the scheduling layer.

The core idea under consideration is a **runtime hybrid/adaptive scheduler (meta-scheduler)** that observes current workload characteristics and worker states, and uses a trained model to dynamically select the most suitable scheduling strategy (or score workers) at runtime rather than relying on a single static algorithm.

Before committing to this design, we must critically evaluate:

- Whether runtime AI-based policy switching actually improves performance/energy over individual algorithms, or if it adds unnecessary complexity.
- **Inference overhead:** Will calling an AI model at runtime slow down scheduling decisions?
- **Training data:** Where will genuine training data come from (e.g., collected from our own controlled benchmark runs of the classical and resource-aware schedulers)?
- **Model simplicity & explainability:** Prefer lightweight, fast, interpretable models (e.g., Decision Trees, Random Forest, or Contextual Bandits) over heavy black-box deep learning models.
- **Fair evaluation:** Compare the AI-assisted hybrid scheduler directly against every individual algorithm under the same experimental workloads, including unseen workload mixes.

## 4.6 Task Execution Module

The system should support computational tasks that can be executed by workers.

Initially, we can use controlled CPU-bound tasks with configurable workload sizes.

The tasks should be sufficiently representative to generate measurable differences in worker utilization and execution behaviour.

We should investigate suitable task types such as:

- CPU-intensive mathematical computations.
- Matrix operations.
- Prime-number calculations.
- Other repeatable computational workloads.

Do not choose tasks randomly. Explain which workload types are suitable for controlled scheduling experiments and why.

Each task should have a unique ID and execution metadata.

## 4.7 Logging and Monitoring Module

The system should record relevant events and measurements.

Possible information to log:

- Task ID.
- Worker ID.
- Scheduling algorithm.
- Task submission time.
- Task assignment time.
- Task start time.
- Task completion time.
- Task execution duration.
- Worker CPU utilization.
- Worker availability.
- Task completion status.
- Scheduling decision.
- Scheduling overhead, where measurable.

Use structured logs such as CSV or JSON so that the experimental data can be analysed later.

## 4.8 Results, Visualization & Optional Practical Application Module

We may use:

- Pandas for processing experimental data.
- Matplotlib for generating comparative graphs across all scheduling algorithms.
- Streamlit (or a similar lightweight Python UI) for an interactive dashboard or practical application layer.

The primary priority is to make the core scheduling engine and comparative evaluation correct, measurable, and reproducible.

Once the core system is working and validated, we will evaluate building a **practical application** on top of this engine (for college submission if feasible). If time or technical scope limits building a polished standalone application, the core comparative analysis system and its experimental findings will serve as the final college deliverable.

---

# 5. Energy-Aware Computing: An Important Technical Requirement

This project is titled Energy-Aware Distributed Task Scheduler, so we must handle the energy aspect carefully.

I do not want you to make misleading claims such as:

"Lower CPU utilization automatically means lower power consumption."

That is not necessarily true.

Actual power consumption depends on multiple factors, including:

- Processor architecture.
- CPU frequency.
- Voltage.
- Hardware power states.
- Memory and storage activity.
- Background processes.
- Workload characteristics.
- System-level power management.

We should distinguish three concepts:

### 5.1 Resource Utilization

This includes measurable system metrics such as CPU utilization and memory utilization.

We can collect these using psutil.

### 5.2 Estimated Energy Consumption

If direct power measurement is unavailable, we may investigate a transparent and documented power-estimation model.

For example, if a suitable power model is defined:

Estimated Energy = Estimated Power × Execution Time

But we must clearly state the assumptions and limitations of the model.

Do not invent arbitrary power values and present them as actual measurements.

### 5.3 Actual Energy Consumption

If practical, investigate whether actual system energy information can be collected using available hardware interfaces or operating-system facilities.

For example, investigate the availability and limitations of Intel RAPL or other platform-specific energy counters.

Do not assume that these interfaces are supported by my hardware or operating system.

First inspect the available environment and explain what is realistically measurable.

### Our Requirement

Recommend the most scientifically defensible approach for our project.

We may initially focus on resource utilization and performance, then add an energy-estimation or measurement component if technically feasible.

If actual energy measurement is unavailable, we must transparently describe the project as using an estimated energy model rather than claiming measured electricity savings.

---

# 6. Experimental Evaluation

I want this project to be more than a program that distributes tasks.

It should have a proper experimental evaluation and **comparative study**.

We should compare **all implemented scheduling algorithms** (classical baselines, Resource-Aware/Energy-Aware, and the AI-assisted hybrid/adaptive scheduler if adopted) under different workload conditions.

Possible experimental dimensions:

- Number of workers.
- Number of submitted tasks.
- Task complexity.
- Worker resource utilization.
- Different workload distributions.
- Monitoring/update frequency.
- Scheduling overhead.

Possible evaluation metrics:

### 6.1 Average Task Completion Time

Measure the average time taken by tasks to complete.

### 6.2 Total Makespan

Measure the total time between the beginning of the experiment and the completion of all submitted tasks.

### 6.3 Throughput

Measure the number of successfully completed tasks per unit of time.

### 6.4 Worker CPU Utilization

Observe how computational load is distributed among workers.

### 6.5 Load Distribution

Investigate whether tasks are distributed evenly or whether certain workers become overloaded.

### 6.6 Scheduling Overhead

Measure the additional time or processing overhead introduced by the scheduling decision and resource-monitoring mechanism.

### 6.7 Energy-Related Metric

If a valid measurement or estimation model is available, compare the energy-related metric under the two scheduling approaches.

Clearly distinguish measured and estimated values.

### Experimental Requirements

- Run both algorithms under comparable workloads.
- Keep experimental conditions consistent.
- Repeat experiments where practical.
- Record raw results.
- Calculate metrics from actual logs.
- Generate graphs using real experimental data.
- Document hardware and software configuration.
- Explain unexpected results instead of hiding them.

Never fabricate results, energy savings, speed improvements, or performance percentages.

If the resource-aware scheduler performs worse in certain conditions, that is also a valid experimental finding and should be analysed.

---

# 7. Technology Stack

The initial proposed technology stack is:

| Component | Technology |
|---|---|
| Programming Language | Python 3 |
| Network Communication | Python Socket Programming |
| Concurrent Execution | Threading / Multiprocessing |
| Resource Monitoring | psutil |
| Data Processing | Pandas |
| Lightweight ML / AI (if adopted) | scikit-learn (lightweight, interpretable models) |
| Graphs and Visualization | Matplotlib |
| Optional Dashboard / Application Layer | Streamlit (after core system is validated) |
| Version Control | Git |
| Development Environment | Fedora Linux |
| Code Editor | Visual Studio Code |

You may suggest changes if there is a strong technical reason, but do not introduce unnecessary technologies or frameworks.

I prefer a relatively lightweight implementation that helps me understand the underlying distributed systems concepts.

---

# 8. Development Constraints and Preferences

Please follow these rules throughout development:

1. Do not generate the entire project in one response.
2. Divide development into small, logical milestones.
3. Explain the purpose of each module before implementing it.
4. Prefer clean and modular code.
5. Avoid unnecessary abstractions and overengineering.
6. Explain important networking, concurrency, and scheduling concepts.
7. Do not introduce a database unless there is a genuine requirement.
8. Do not introduce a web application or dashboard before the core system works.
9. Keep the implementation compatible with Fedora Linux wherever possible.
10. Use Git and suggest meaningful commits after completed milestones.
11. When modifying existing files, inspect the current project structure and code first.
12. Do not overwrite working code unnecessarily.
13. When an error occurs, explain its root cause instead of merely providing a replacement file.
14. Write tests for important components.
15. Keep a record of completed and pending features.
16. Clearly distinguish implemented features from planned features.
17. Do not claim that a feature works until it has actually been tested.
18. Prefer standard Python libraries wherever they are sufficient.

---

# 9. Research and Academic Requirements

I also want this project to provide a foundation for a technically meaningful academic report and potentially a research paper.

Therefore, while designing and implementing the system, maintain proper technical documentation.

We should document:

- Problem definition.
- Motivation.
- Related work.
- Research gap or project-specific limitation being investigated.
- System architecture.
- Scheduling algorithms.
- Resource-monitoring methodology.
- Experimental setup.
- Hardware and software configuration.
- Workload characteristics.
- Evaluation metrics.
- Experimental results.
- Limitations.
- Future research possibilities.

Do not invent a research gap or claim that our algorithm is novel without conducting a proper literature review.

Help me distinguish between:

- Existing approaches from published research.
- Our implementation choices.
- Our experimental observations.
- Potential contributions of our project.

When we reach the research stage, help me identify whether the results are sufficiently meaningful for a research paper or whether the work is better presented as an academic engineering project.

Any paper references should be genuine and verifiable.

---

# 10. Future Scope

The architecture should be designed so that future improvements remain possible.

Potential future extensions include:

- Considering CPU, memory, and I/O profiles together.
- Introducing heterogeneous worker processing-capacity profiles.
- Testing heterogeneous workers across separate physical machines.
- Implementing more sophisticated energy-estimation models.
- Adding fault tolerance, failure detection, and task recovery.
- Exploring adaptive monitoring intervals.
- Advanced reinforcement-learning-based scheduling beyond lightweight runtime policy selection.

These are possible extensions, not mandatory features of the initial implementation.

Do not implement them prematurely.

---

# 11. What I Expect From You Right Now

Before writing code, I want you to analyse this complete project brief.

Start by doing the following:

**Step 1 – Project Feasibility Analysis**

Evaluate whether this project is technically feasible for a B.Tech major project.

Identify its strengths, weaknesses, difficult components, and potential implementation risks.

**Step 2 – Critical Technical Review**

Identify any ambiguity, unrealistic assumptions, missing components, or weaknesses in the proposed architecture.

In particular, examine:
- Which set of CPU/task scheduling algorithms makes the strongest and cleanest comparative study.
- Whether our proposed resource-aware scheduling approach is technically meaningful and how the energy-aware aspect can be made scientifically defensible.
- Whether and how an **AI-assisted runtime hybrid/adaptive scheduler** should be integrated (including trade-offs like inference overhead, training data, and whether it genuinely adds value).
- What **practical application** could realistically be built on top of the core engine for college submission, vs falling back to the comparative study deliverable.

Do not agree with every idea automatically. Criticise weak decisions and suggest improvements.

**Step 3 – Finalize the Project Scope**

Recommend a realistic minimum viable implementation that can be completed first.

Separate the features into:

- Core mandatory features.
- Important improvements.
- Optional extensions.

Make sure that the core implementation is sufficiently substantial for a B.Tech major project.

**Step 4 – Propose the Final Architecture**

Provide:

- A clear architecture explanation.
- A system workflow.
- A component breakdown.
- A proposed folder structure.
- A communication protocol design.
- A scheduling-module design.
- A logging and experiment-data design.

Use diagrams or Mermaid flowcharts where useful.

**Step 5 – Development Roadmap**

Create a milestone-based implementation roadmap.

For every milestone, explain:

- What we are building.
- Why it is necessary.
- What concepts I need to understand.
- What files/modules will be created.
- How to implement it.
- How to test it.
- What the expected output should look like.
- What must be completed before moving to the next milestone.

**Step 6 – Start With Milestone 1 Only**

Do not immediately generate the complete codebase.

First explain the architecture and the decisions we need to finalize.

Then guide me through the first implementation milestone.

Wait for my feedback and test results before proceeding to the next major milestone.

---

# 12. Final Instruction

Treat this as a serious distributed systems and green computing project, not just a basic Python socket-programming assignment.

My goal is to build something that I understand deeply, can demonstrate confidently during my college evaluation, can analyse using proper experiments, and can document professionally.

Prioritize technical correctness, reproducibility, maintainability, and honest experimental evaluation over unnecessary features or impressive-looking but unsupported claims.

Let's build this project properly, one milestone at a time.