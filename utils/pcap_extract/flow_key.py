from __future__ import annotations

import hashlib
import ipaddress
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Endpoint:
    address: str
    port: int

    def normalized(self) -> "Endpoint":
        return Endpoint(ipaddress.ip_address(self.address).compressed.lower(), int(self.port))


@dataclass(frozen=True)
class FlowKey:
    ip_version: int
    protocol: int
    left: Endpoint
    right: Endpoint

    @classmethod
    def bidirectional(
        cls,
        *,
        ip_version: int,
        protocol: int,
        src_address: str,
        dst_address: str,
        src_port: int = 0,
        dst_port: int = 0,
    ) -> "FlowKey":
        source = Endpoint(src_address, src_port).normalized()
        destination = Endpoint(dst_address, dst_port).normalized()
        left, right = sorted((source, destination))
        return cls(int(ip_version), int(protocol), left, right)

    def stable_string(self) -> str:
        return (
            f"v{self.ip_version}|p{self.protocol}|"
            f"{self.left.address}:{self.left.port}|{self.right.address}:{self.right.port}"
        )

    def stable_digest(self) -> str:
        return hashlib.sha256(self.stable_string().encode("utf-8")).hexdigest()
