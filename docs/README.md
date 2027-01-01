# Project Documentation

This directory contains the technical documentation, development records, experimental results, and architectural decisions of the Vector Search Engine project.

## Documentation Categories

| Category | Directory | Purpose |
|---|---|---|
| Learning Notes | `learning-notes/` | Record technical concepts, algorithms, and theoretical understanding. |
| Development Log | `development-log/` | Record implementation progress, debugging processes, and completed development tasks. |
| Experiment Log | `experiment-log/` | Record experimental configurations, measurements, results, and analysis. |
| Design Documents | `design/` | Record system architecture, technical decisions, and design rationale. |

## Directory Structure

```text
docs/
├── README.md
├── learning-notes/
│   ├── cuda/
│   ├── algorithms/
│   └── performance/
├── development-log/
│   └── 2027/
├── experiment-log/
│   └── results/
└── design/
```

## Documentation Guidelines

### 1. Learning Notes

Learning Notes document technical knowledge and theoretical understanding.

Typical topics include:

- CUDA programming model
- GPU thread hierarchy
- Memory hierarchy
- Parallel reduction
- Vector distance algorithms
- Top-K selection
- Memory coalescing and occupancy

Documents should explain concepts, relevant principles, examples, and their application to this project.

### 2. Development Log

Development Logs record actual engineering work.

Each entry should describe:

- Development objectives
- Implementation details
- Files and modules involved
- Problems encountered
- Debugging and solutions
- Build and validation results
- Current status and next steps

Only completed and verified work should be described as completed.

### 3. Experiment Log

Experiment Logs preserve reproducible experimental evidence.

Each experiment should record, where applicable:

- Experiment objective
- Hardware and software environment
- Dataset and workload configuration
- Algorithm and implementation version
- Compilation configuration
- Measurement methodology
- Raw results
- Analysis and conclusions

Measured results must be distinguished from theoretical estimates. Do not fabricate missing measurements.

### 4. Design Documents

Design Documents explain the architecture and technical decisions.

Typical topics include:

- Overall system architecture
- Vector data representation and memory layout
- CPU search engine
- CUDA search engine
- Top-K selection
- Adaptive execution planner
- Benchmark architecture

Design decisions should include their rationale, alternatives, trade-offs, and implementation status.

## Naming Conventions

- Use lowercase English filenames with hyphens.
- Use `.md` as the documentation format.
- Use ISO-style dates: `YYYY-MM-DD`.
- Organize development logs by year.
- Give experiment records descriptive names.
- Keep filenames stable when updating an existing document.

Examples:

- `2027-01-01-project-foundation.md`
- `2027-01-01-cuda-distance-validation.md`
- `cuda-programming-model.md`
- `system-architecture.md`

## Documentation Status

Documents should distinguish between the following statuses:

- **Proposed**: A design or task that has been proposed but not implemented.
- **In Progress**: Currently being implemented or investigated.
- **Implemented**: Implementation is complete.
- **Verified**: Validation has been performed and the result is recorded.
- **Deprecated**: No longer used, retained for historical reference.

Implementation and verification are not interchangeable. A feature may be implemented without having been fully verified.

## Research and Reproducibility Principles

1. Record actual development and experimental progress.
2. Preserve important design decisions and their rationale.
3. Keep experimental configurations and results traceable.
4. Distinguish measured performance from theoretical analysis.
5. Do not claim performance improvements without controlled comparisons.
6. Update documentation when implementation or design decisions change.
7. Do not commit large benchmark datasets or generated build artifacts.

---

**Project:** Vector Search Engine

**Research Direction:** Design and Optimization of a High-Performance C++/CUDA Vector Search Engine for Variable-Batch Workloads.