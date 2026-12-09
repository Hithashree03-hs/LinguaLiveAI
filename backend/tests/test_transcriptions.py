from uuid import uuid4

from fastapi.testclient import TestClient

from tests.conftest import register_and_get_headers


def test_transcription_crud_and_idempotency(client: TestClient) -> None:
    headers, _ = register_and_get_headers(client, email="creator@example.com")

    req_id = str(uuid4())
    create_payload = {
        "title": "Team Standup Hinglish",
        "transcript": "Hello team, aaj hum sprint review kar rahe hain.",
        "language": "hi-en",
        "duration": 18.5,
        "client_request_id": req_id,
    }
    res1 = client.post("/api/transcriptions", json=create_payload, headers=headers)
    assert res1.status_code == 201
    created = res1.json()
    assert created["title"] == "Team Standup Hinglish"
    assert created["language"] == "hi-en"
    assert created["duration"] == 18.5

    # Repeating with the same client_request_id must not create a duplicate
    res2 = client.post("/api/transcriptions", json=create_payload, headers=headers)
    assert res2.status_code == 201
    assert res2.json()["id"] == created["id"]

    # Retrieve single
    get_res = client.get(f"/api/transcriptions/{created['id']}", headers=headers)
    assert get_res.status_code == 200
    assert get_res.json()["transcript"] == create_payload["transcript"]

    # Update title & transcript
    put_res = client.put(
        f"/api/transcriptions/{created['id']}",
        json={
            "title": "Updated Standup Notes",
            "transcript": "Hello team, aaj hum sprint review aur deployment plan discuss kar rahe hain.",
            "language": "hi-en",
        },
        headers=headers,
    )
    assert put_res.status_code == 200
    assert put_res.json()["title"] == "Updated Standup Notes"
    assert "deployment plan" in put_res.json()["transcript"]

    # Stats endpoint reflects saved record
    stats_res = client.get("/api/transcriptions/stats", headers=headers)
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert stats["total_transcriptions"] == 1
    assert stats["total_duration_seconds"] == 18.5
    assert len(stats["recent_transcriptions"]) == 1

    # Delete transcription
    del_res = client.delete(f"/api/transcriptions/{created['id']}", headers=headers)
    assert del_res.status_code == 204

    after_del = client.get(f"/api/transcriptions/{created['id']}", headers=headers)
    assert after_del.status_code == 404


def test_transcription_search_filter_sort_pagination(client: TestClient) -> None:
    headers, _ = register_and_get_headers(client, email="searcher@example.com")

    samples = [
        {"title": "Alpha English Call", "transcript": "Discussing quarterly architecture", "language": "en", "duration": 10.0},
        {"title": "Beta Hindi Note", "transcript": "आज मौसम बहुत सुहावना है", "language": "hi", "duration": 25.0},
        {"title": "Gamma Mixed Sync", "transcript": "Project launch अगले हफ्ते होगा", "language": "hi-en", "duration": 42.0},
        {"title": "Delta English Note", "transcript": "Follow up action items", "language": "en", "duration": 15.0},
    ]
    for item in samples:
        res = client.post("/api/transcriptions", json=item, headers=headers)
        assert res.status_code == 201

    # Search by transcript content
    search_res = client.get("/api/transcriptions?search=architecture", headers=headers)
    assert search_res.status_code == 200
    assert search_res.json()["total"] == 1
    assert search_res.json()["items"][0]["title"] == "Alpha English Call"

    # Filter by language
    lang_res = client.get("/api/transcriptions?language=en", headers=headers)
    assert lang_res.status_code == 200
    assert lang_res.json()["total"] == 2

    # Sort by duration descending + pagination
    page1 = client.get(
        "/api/transcriptions?sort_by=duration&sort_order=desc&page=1&page_size=2",
        headers=headers,
    )
    assert page1.status_code == 200
    body1 = page1.json()
    assert body1["total"] == 4
    assert body1["total_pages"] == 2
    assert len(body1["items"]) == 2
    assert body1["items"][0]["duration"] == 42.0

    page2 = client.get(
        "/api/transcriptions?sort_by=duration&sort_order=desc&page=2&page_size=2",
        headers=headers,
    )
    assert page2.status_code == 200
    assert page2.json()["items"][1]["duration"] == 10.0


def test_user_data_isolation(client: TestClient) -> None:
    headers_a, _ = register_and_get_headers(client, name="User A", email="usera@example.com")
    headers_b, _ = register_and_get_headers(client, name="User B", email="userb@example.com")

    create_res = client.post(
        "/api/transcriptions",
        json={
            "title": "Private Record A",
            "transcript": "Confidential notes for User A",
            "language": "en",
            "duration": 12.0,
        },
        headers=headers_a,
    )
    assert create_res.status_code == 201
    record_id = create_res.json()["id"]

    # User B cannot view, update, delete, or list User A's transcription
    assert client.get(f"/api/transcriptions/{record_id}", headers=headers_b).status_code == 404
    assert (
        client.put(
            f"/api/transcriptions/{record_id}",
            json={"title": "Hijacked"},
            headers=headers_b,
        ).status_code
        == 404
    )
    assert client.delete(f"/api/transcriptions/{record_id}", headers=headers_b).status_code == 404

    list_b = client.get("/api/transcriptions", headers=headers_b).json()
    assert list_b["total"] == 0

    stats_b = client.get("/api/transcriptions/stats", headers=headers_b).json()
    assert stats_b["total_transcriptions"] == 0
