from hayhooks.server.pipelines.utils import (
    chat_messages_from_openai_response,
    get_input_files,
    get_last_user_input_text,
)


class TestGetLastUserInputText:
    def test_standard_input_text(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_text", "text": "Hello world"}],
            }
        ]
        assert get_last_user_input_text(items) == "Hello world"

    def test_returns_last_user_message(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_text", "text": "First"}],
            },
            {
                "role": "assistant",
                "type": "message",
                "content": [{"type": "output_text", "text": "Response"}],
            },
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_text", "text": "Second"}],
            },
        ]
        assert get_last_user_input_text(items) == "Second"

    def test_string_content_shorthand(self):
        items = [{"role": "user", "type": "message", "content": "Hello shorthand"}]
        assert get_last_user_input_text(items) == "Hello shorthand"

    def test_type_none_is_accepted(self):
        items = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "No type key"}],
            }
        ]
        assert get_last_user_input_text(items) == "No type key"

    def test_empty_list(self):
        assert get_last_user_input_text([]) is None

    def test_no_user_messages(self):
        items = [
            {
                "role": "assistant",
                "type": "message",
                "content": [{"type": "output_text", "text": "Hi"}],
            }
        ]
        assert get_last_user_input_text(items) is None

    def test_non_dict_items_skipped(self):
        items = ["not a dict", 42, None, {"role": "user", "content": "Valid"}]
        assert get_last_user_input_text(items) == "Valid"

    def test_non_dict_content_parts_skipped(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": ["string part", 123, {"type": "input_text", "text": "Real text"}],
            }
        ]
        assert get_last_user_input_text(items) == "Real text"

    def test_function_call_output_only(self):
        items = [
            {
                "role": "user",
                "type": "function_call_output",
                "content": [{"type": "input_text", "text": "Should skip"}],
            }
        ]
        assert get_last_user_input_text(items) is None

    def test_empty_content_list(self):
        items = [{"role": "user", "type": "message", "content": []}]
        assert get_last_user_input_text(items) is None

    def test_multiple_content_parts_returns_last_input_text(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [
                    {"type": "input_text", "text": "First part"},
                    {"type": "input_image", "url": "http://example.com/img.png"},
                    {"type": "input_text", "text": "Last part"},
                ],
            }
        ]
        assert get_last_user_input_text(items) == "Last part"


class TestGetInputFiles:
    def test_extracts_single_file(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [
                    {"type": "input_text", "text": "Summarize"},
                    {"type": "input_file", "file_id": "file-abc123"},
                ],
            }
        ]
        result = get_input_files(items)
        assert len(result) == 1
        assert result[0]["file_id"] == "file-abc123"

    def test_extracts_multiple_files(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [
                    {"type": "input_file", "file_id": "file-aaa"},
                    {"type": "input_file", "file_id": "file-bbb"},
                ],
            }
        ]
        result = get_input_files(items)
        assert [f["file_id"] for f in result] == ["file-aaa", "file-bbb"]

    def test_extracts_from_multiple_user_messages(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_file", "file_id": "file-1"}],
            },
            {
                "role": "assistant",
                "type": "message",
                "content": [{"type": "output_text", "text": "OK"}],
            },
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_file", "file_id": "file-2"}],
            },
        ]
        result = get_input_files(items)
        assert [f["file_id"] for f in result] == ["file-1", "file-2"]

    def test_skips_non_user_roles(self):
        items = [
            {
                "role": "assistant",
                "type": "message",
                "content": [{"type": "input_file", "file_id": "file-nope"}],
            }
        ]
        assert get_input_files(items) == []

    def test_skips_string_content(self):
        items = [{"role": "user", "type": "message", "content": "Just text, no files"}]
        assert get_input_files(items) == []

    def test_empty_list(self):
        assert get_input_files([]) == []

    def test_skips_non_dict_items(self):
        items = ["garbage", 42, {"role": "user", "content": [{"type": "input_file", "file_id": "file-ok"}]}]
        result = get_input_files(items)
        assert len(result) == 1
        assert result[0]["file_id"] == "file-ok"

    def test_skips_non_dict_content_parts(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": ["not a dict", {"type": "input_file", "file_id": "file-ok"}],
            }
        ]
        result = get_input_files(items)
        assert len(result) == 1

    def test_skips_input_file_without_file_id(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_file"}],
            }
        ]
        assert get_input_files(items) == []

    def test_preserves_extra_keys(self):
        items = [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_file", "file_id": "file-x", "filename": "doc.pdf"}],
            }
        ]
        result = get_input_files(items)
        assert result[0]["filename"] == "doc.pdf"


def _call(call_id: str) -> dict:
    return {"type": "function_call", "call_id": call_id, "name": "weather", "arguments": f'{{"city": "{call_id}"}}'}


def _output(call_id: str) -> dict:
    return {"type": "function_call_output", "call_id": call_id, "output": f"result {call_id}"}


def _outline(items: list[dict]) -> list[tuple[str, list[str | None]]]:
    """Role of every converted message, with the ids of the tool calls it makes or answers."""
    return [
        (message.role.value, [c.id for c in message.tool_calls] + [r.origin.id for r in message.tool_call_results])
        for message in chat_messages_from_openai_response(items)
    ]


class TestChatMessagesFromOpenAIResponse:
    def test_parallel_function_calls_share_one_assistant_message(self):
        items = [{"role": "user", "content": "Weather?"}, _call("a"), _call("b"), _output("a"), _output("b")]

        assert _outline(items) == [("user", []), ("assistant", ["a", "b"]), ("tool", ["a"]), ("tool", ["b"])]
        tool_calls = chat_messages_from_openai_response(items)[1].tool_calls
        assert [call.arguments for call in tool_calls] == [{"city": "a"}, {"city": "b"}]

    def test_skipped_items_do_not_split_parallel_function_calls(self):
        items = [_call("a"), {"type": "reasoning", "id": "rs_1", "summary": []}, _call("b"), _output("a"), _output("b")]

        assert _outline(items) == [("assistant", ["a", "b"]), ("tool", ["a"]), ("tool", ["b"])]

    def test_reasoning_with_role_and_text_does_not_split_parallel_function_calls(self):
        reasoning = {
            "type": "reasoning",
            "role": "assistant",
            "content": [{"type": "reasoning_text", "text": "Two cities, two calls."}],
        }
        items = [_call("a"), reasoning, _call("b"), _output("a"), _output("b")]

        assert _outline(items) == [("assistant", ["a", "b"]), ("tool", ["a"]), ("tool", ["b"])]

    def test_parallel_function_calls_in_openai_format(self):
        items = [{"role": "assistant", "content": "Let me check."}, _call("a"), _call("b"), _output("a"), _output("b")]

        messages = [message.to_openai_dict_format() for message in chat_messages_from_openai_response(items)]

        assert [message["role"] for message in messages] == ["assistant", "assistant", "tool", "tool"]
        assert messages[0]["content"] == "Let me check."
        assert [call["id"] for call in messages[1]["tool_calls"]] == ["a", "b"]
        assert [message["tool_call_id"] for message in messages[2:]] == ["a", "b"]

    def test_sequential_function_calls_stay_separate(self):
        items = [_call("a"), _output("a"), _call("b"), _output("b")]

        assert _outline(items) == [("assistant", ["a"]), ("tool", ["a"]), ("assistant", ["b"]), ("tool", ["b"])]

    def test_function_call_is_not_merged_into_assistant_text(self):
        items = [{"role": "assistant", "content": "Let me check."}, _call("a"), _output("a")]

        assert _outline(items) == [("assistant", []), ("assistant", ["a"]), ("tool", ["a"])]
