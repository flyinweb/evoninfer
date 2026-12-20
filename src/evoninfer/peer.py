"""Nonblocking client checks at the boundary between queueing and inference."""

import socket


def check_peer(connection: socket.socket) -> None:
    """Reject a pending transport failure without reading the request socket.

    A clean TCP FIN can mean that the caller has finished sending bytes but
    still expects an answer. Only treat an actual socket error as a failure.
    SO_ERROR clears the pending error, so the caller must end the request.
    """
    if connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
        raise ConnectionResetError("Client transport failed before inference")
