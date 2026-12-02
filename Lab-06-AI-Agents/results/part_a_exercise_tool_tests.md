# Part A Exercise - Multi-Tool Agent Test Results

- Model: `llama3.2:3b` (Ollama, temperature 0)
- Run at: 2026-12-02 12:22
- `D:\MSC AI` from the lab sheet was replaced by `C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents` (no D: drive on this machine).
- Passed: **6/6**

| No. | User query | Expected tool | Selected tool | Arguments | Tool result | Agent answer | Time (s) | Pass |
|---|---|---|---|---|---|---|---:|:---:|
| 1 | Calculate 25 × 4 | `open_calculator` | `open_calculator` | {'expression': '25*4'} | Entered 25*4 into Windows Calculator. Result = 100 | The result of 25 × 4 is 100. | 4.43 | PASS |
| 2 | What is the date today? | `get_current_datetime` | `get_current_datetime` | {} | Today is Wednesday, 02 December 2026. The local time is 12:21:35 (UTC+05:30). | The current date is Wednesday, December 2, 2026. | 6.23 | PASS |
| 3 | Open Notepad and write Hello Students | `open_notepad` | `open_notepad` | {'text': 'Hello Students'} | Opened Notepad (agent_note_20261202_122142.txt) and wrote: Hello Students | The text "Hello Students" is now in Notepad. | 8.12 | PASS |
| 4 | Find all PDF files in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents | `search_files` | `search_files` | {'directory': 'C:\\Users\\user\\yr3\\assingments\\LLM-Practical-Portfolio\\Lab-06-AI-Agents', 'extension': 'pdf'} | Found 1 file(s) in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents:<br>- C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents\Lab sheet 6.pdf | It seems you're looking for PDF files in a specific folder. The search_files tool found one PDF file: Lab sheet 6.pdf. | 9.47 | PASS |
| 5 | Create a file called test.txt in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents with Hello World | `create_text_file` | `create_text_file` | {'directory': 'C:\\Users\\user\\yr3\\assingments\\LLM-Practical-Portfolio\\Lab-06-AI-Agents', 'filename': 'test.txt', 'content': 'Hello World'} | Created C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents\test.txt containing: Hello World | The file "test.txt" has been created in the specified directory with the given content. | 9.59 | PASS |
| 6 | Show my computer specifications | `get_system_info` | `get_system_info` | {} | Operating system: Windows 11 (version 10.0.26300, AMD64)<br>Processor: 13th Gen Intel(R) Core(TM) i7-13650HX<br>CPU cores: 14 physical / 20 logical<br>Memory (RAM): 15.6 GB total, 0.7 GB available (95% in use) | Your computer is running Windows 11, a 64-bit operating system, with an Intel Core i7-13650HX processor, 14 physical and 20 logical CPU cores, and 15.6 GB of RAM. | 7.32 | PASS |
