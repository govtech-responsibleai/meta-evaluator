# Deployment Options for Annotation Platform

Choose the deployment method that best fits your data security requirements and infrastructure.

## Run Locally
Run the annotation platform on your local machine.

```python
from meta_evaluator import MetaEvaluator

evaluator = MetaEvaluator(project_dir="my_project", load=True)
evaluator.launch_annotator(port=8000)  # Access at http://localhost:8000
```

By default, the server binds to `127.0.0.1`, so only your own machine can connect. The annotation API has no authentication. To let other machines on your network connect, pass `host="0.0.0.0"`. Do this only on a network that you trust.

```python
evaluator.launch_annotator(
    port=8000,
    host="0.0.0.0",
    allowed_hosts=["annotate.example.com", "192.168.1.20"],
)
```

### Host header check

The server checks the `Host` header of each request. It refuses a request for an unknown host with HTTP 400. This stops DNS rebinding attacks, where a malicious web page makes your browser send requests to the annotation server.

The server always accepts `localhost` and `127.0.0.1`. With `use_ngrok=True`, it also accepts `*.ngrok-free.app`, `*.ngrok-free.dev`, `*.ngrok.app`, `*.ngrok.dev`, and `*.ngrok.io`. Use `allowed_hosts` to add the host names or IP addresses that annotators type in the browser to reach the server, without URL schemes or ports. A name that starts with `*.` matches all subdomains.

!!! warning
    If you bind to `0.0.0.0` (or any address that is not loopback) and do not give `allowed_hosts`, the server accepts every host and logs a warning. DNS rebinding protection is then off. Give `allowed_hosts` to turn it on.

## Remote Access with ngrok
Share your annotation interface with remote annotators via public URL.

If you wish to share your annotation interface with remote annotators and your data is not classified, you can use ngrok to create a public URL that anyone with the link can access.

1. **Install ngrok:** [https://ngrok.com/download/](https://ngrok.com/download/)

2. **Authenticate:**
    ```bash
    ngrok authtoken YOUR_TOKEN  # Free account required
    ```

3. **Launch with ngrok:**
    ```python
    from meta_evaluator import MetaEvaluator

    evaluator = MetaEvaluator(project_dir="my_project", load=True)

    # Basic ngrok tunnel - creates a public URL
    evaluator.launch_annotator(
        port=8000,
        use_ngrok=True
    )
    ```

**How it works:**

ngrok creates a tunnel from a public URL (e.g., `https://abc123.ngrok.io`) to your local machine. Remote annotators can access the interface through this URL without needing VPN or complex network setup. In ngrok mode, the server always binds to `127.0.0.1`, and the `host` argument is ignored.

!!! warning "Data Security"
    **Only use ngrok if your data is not classified.** ngrok creates a publicly accessible URL that exposes your local annotation interface to the internet. Anyone with the URL can access your interface. 


**Advanced: Traffic Policy Files**

```python
evaluator.launch_annotator(
    port=8000,
    use_ngrok=True,
    traffic_policy_file="ngrok_policy.yaml"
)
```

**Traffic policy files** allow advanced configuration including login authentication, IP restrictions, custom headers, and more.
For examples and detailed configuration, see: [ngrok Traffic Policy Documentation](https://ngrok.com/docs/traffic-policy/)


## Docker Deployment

Deploy the annotation platform on any hosting provider (cloud servers, on-premise infrastructure, etc.).

Docker deployment offers several advantages, especially when working with sensitive or classified data. It allows you to deploy the annotation platform entirely within your own infrastructure and gate your data and annotations. 

Install Docker on your host environment (your local machine or server where Docker will run):

- **Docker**: [Install Docker](https://docs.docker.com/get-docker/)
- **Docker Compose**: Included with Docker Desktop, or [install separately](https://docs.docker.com/compose/install/)

**Download Docker templates:**

Download Dockerfile and docker-compose.yml templates:
```bash
curl -O https://raw.githubusercontent.com/govtech-responsibleai/meta-evaluator/refs/heads/main/docker/Dockerfile
curl -O https://raw.githubusercontent.com/govtech-responsibleai/meta-evaluator/refs/heads/main/docker/docker-compose.yml
```

Or manually download the files:

- Download manually: [Dockerfile](https://raw.githubusercontent.com/govtech-responsibleai/meta-evaluator/main/docker/Dockerfile)
- View template: [docker-compose.yml](https://github.com/govtech-responsibleai/meta-evaluator/blob/main/docker/docker-compose.yml)

**About the templates:**

- The **Dockerfile** template can be used directly as it downloads the necessary Python version and packages, but you may modify it according to your environment needs.
- The **docker-compose.yml** template must be modified as it contains project-specific configurations such as file paths, build context, and the command to run your annotation script.

!!! note
    Using Docker Compose is optional. Depending on the complexity of your setup, you may choose to use `docker build` and `docker run` commands directly instead.

### Local Machine

Ensure you have downloaded the Docker templates above and are in the directory containing the Dockerfile and docker-compose.yml.

1.  **Prepare your script:**

    Create your `run_annotation.py` script to load your task/data and launch the annotator. See the [Annotation Guide](annotation.md) on how to set up the script.

    Inside a container, the annotator must listen on all interfaces, or the Docker port mapping cannot reach it. Pass `host="0.0.0.0"` to `launch_annotator`. The `Dockerfile`, `Dockerfile.airbase`, and `docker-compose.yml` templates set the `ANNOTATOR_HOST` environment variable to `0.0.0.0`, so your script can read it.

    Also give `allowed_hosts`, so that the [Host header check](#host-header-check) stays on. The `docker-compose.yml` template has an optional `ANNOTATOR_ALLOWED_HOSTS` variable. It is a comma-separated list of host names, and your script can read it:

    ```python
    import os

    allowed_hosts = [
        h.strip()
        for h in os.environ.get("ANNOTATOR_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    ]
    evaluator.launch_annotator(
        port=int(os.environ.get("PORT", 8000)),
        host=os.environ.get("ANNOTATOR_HOST"),
        allowed_hosts=allowed_hosts or None,
    )
    ```

    The template sets `ANNOTATOR_ALLOWED_HOSTS` to `localhost` by default. This is enough when you open the interface at `http://localhost:8000`. If the variable is empty, the server accepts every host and logs a warning.

2.  **Build and run:**

    ```bash
    docker compose build
    docker compose up

    ```

3. **Access at `http://localhost:8000`**

### Server

1.  **SSH into your server:**

    ```bash
    ssh user@server-ip
    ```

2.  **Set up workspace on server:**

    Download the Docker templates (see instructions above) and upload them to your server. Ensure you are in the directory containing the Dockerfile and docker-compose.yml.

    ```bash
    # Create workspace directory
    mkdir workspace && cd workspace

    # Upload Dockerfile and docker-compose.yml to this directory
    ```

3.  **Prepare and upload your script and data:**

    Create your `run_annotation.py` script to load your task/data and launch the annotator. See the [Annotation Guide](annotation.md) on how to set up the script. As for a local machine, pass `host="0.0.0.0"` (or `host=os.environ.get("ANNOTATOR_HOST")`) to `launch_annotator`, so that the container's port mapping can reach the server. Also pass `allowed_hosts` with the host name or IP address that annotators use to reach the server, for example `allowed_hosts=["server-ip"]`. You can set it with `ANNOTATOR_ALLOWED_HOSTS` in `docker-compose.yml`.

    ```bash
    scp run_annotation.py data.csv user@server-ip:~/workspace/
    ```

    Your project directory should look like this:

    ```
    ~/workspace/
    ├── Dockerfile             # Downloaded in step 2
    ├── docker-compose.yml     # Downloaded and configured in step 2
    ├── run_annotation.py      # Uploaded in step 3
    └── data.csv               # Uploaded in step 3
    ```

4.  **Build and Run:**

    The `docker-compose.yml` template publishes the port on `127.0.0.1` of the host by default, so only the host itself can reach it. The annotation server has no authentication. To let annotators reach it from other machines, set `ANNOTATOR_PUBLISH_IP` on purpose, and put an authenticating reverse proxy or network controls in front of it.

    ```bash
    # Build the image
    docker compose build

    # Run the annotation platform and publish the port on all host interfaces
    ANNOTATOR_PUBLISH_IP=0.0.0.0 docker compose up
    ```

    If a reverse proxy runs on the same host, keep the default `127.0.0.1` and point the proxy at it.

5.  **Access at `http://server-ip:8000`**

6.  **After annotation, copy project directory back to local:**
   ```bash
   # From your laptop - copy the project folder with annotations
   scp -r user@server-ip:~/workspace/my_project ./
   ```

Configure network access, authentication, and security based on your hosting provider's capabilities.

