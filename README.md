# TVOffload: Offloading Tool Outputs from the Context Window into TVCache

TVOffload keeps long outputs of tool call in tool-value cache and get it on demand. It has two mechanism to prevent the agent's context window from exceeding:
* **excerpt**: When agent invokes a tool call, TVOffload provides a "summary" of the output and a reference to the full output to the agent.
* **fetch**: Agent can fetch a piece of information on demand via a reference to the tool output and the range/path to the information which it wants to fetch.

## Design

TVOffload builds on the

## Installation

## Usage
