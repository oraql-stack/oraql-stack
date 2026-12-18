# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's private vulnerability reporting: the **Report a vulnerability**
button under this repository's **Security** tab. Do not open a public issue for them.

Include what you found, how to reproduce it and what it affects. You should get a first answer within two weeks.

## Scope

oraql is research software that simulates neutral-atom quantum computers; it controls no hardware. The parts that take
input from outside are the most relevant:

- `oraql.lab.mcp_server` and `oraql.lab.jobs`: the MCP server's tools, which start sampling jobs, read and write job
  directories, and import pulse, code and decoder plugins (only the packages in `ORAQL_LAB_PLUGINS`, which the server
  defaults to oraql's own);
- the loaders of contract documents, calibration records, Pulser sequences and sample files.

Only the latest release is supported.
