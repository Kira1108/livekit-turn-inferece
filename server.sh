CONTAINER_NAME="livekit-inference"

if [ "$(docker ps -aq -f name=$CONTAINER_NAME)" ]; then
    echo "Stopping existing container..."
    docker stop $CONTAINER_NAME
    echo "Removing existing container..."
    docker rm $CONTAINER_NAME
fi

echo "Starting new container..."
docker run -d \
    --name $CONTAINER_NAME \
    -v "$(pwd)":/app \
    -e TZ="Asia/Shanghai" \
    -p 8123:8000 \
    $CONTAINER_NAME 
echo "Container started successfully!"
docker logs -f $CONTAINER_NAME