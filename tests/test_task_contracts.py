from datetime import UTC

import pytest
from pydantic import ValidationError

from inference.task_contracts import TaskJob, TaskRequest


def test_task_request_defaults_to_safe_local_preference() -> None:
    request = TaskRequest(kind="video_generation", input={"prompt": "A cinematic product film"})
    assert request.constraints.policy == "prefer_local"
    assert request.constraints.allow_fallback is True
    assert request.model is None


def test_task_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TaskRequest(kind="chat", input={"messages": []}, vendor_payload={"secret": "x"})


def test_task_job_has_stable_async_lifecycle_shape() -> None:
    job = TaskJob(kind="image_generation", status="running", progress=0.5)
    assert job.id.startswith("job_")
    assert job.object == "inference.task"
    assert job.created_at.tzinfo == UTC
    assert job.progress == 0.5


def test_task_job_rejects_out_of_range_progress() -> None:
    with pytest.raises(ValidationError):
        TaskJob(kind="audio_speech", progress=1.5)
