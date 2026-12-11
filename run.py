import uvicorn
if __name__ == "__main__":
    print("NEXUS AI -> http://127.0.0.1:8000"); uvicorn.run("nexus.api:app", host="127.0.0.1", port=8000)
