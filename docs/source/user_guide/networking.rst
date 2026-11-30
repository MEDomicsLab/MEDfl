Networking across institutions
==============================

Clients must be able to open a connection to the server's ``host:port``. Only
the server needs to accept incoming connections; clients only make outgoing
ones. In practice, hospital machines are often behind NAT, firewalls or
institutional VPNs, and the server may have no public address.

The simplest robust solution is a **private overlay network**. This guide uses
`Tailscale <https://tailscale.com>`_, a WireGuard-based mesh VPN. Any VPN that
gives the machines mutually reachable addresses works the same way.

Why an overlay network
----------------------

- No port forwarding and, in most cases, no firewall change.
- End-to-end encryption by default.
- Each machine gets a stable private address (``100.x.y.z``).
- Only machines you authorize can join the network.

Setup
-----

1. **Create an account** at https://tailscale.com with an identity provider
   (Google, GitHub, Microsoft, ...).

2. **Install Tailscale on every machine**: the server and each client.

   Linux:

   .. code-block:: bash

      curl -fsSL https://tailscale.com/install.sh | sh
      sudo tailscale up

   macOS:

   .. code-block:: bash

      brew install --cask tailscale
      sudo tailscale up

   Windows: download the installer from https://tailscale.com/download, run
   it and log in.

3. **Check that all machines are on the same tailnet**:

   .. code-block:: bash

      tailscale status

   .. code-block:: text

      100.65.215.27   server-node        linux    active
      100.72.88.14    client-hospital-1  windows  active
      100.91.33.52    client-hospital-2  linux    active

Configure MEDfl
---------------

The server listens on all interfaces as usual. It does not need to know about
Tailscale:

.. code-block:: python

   FederatedServer(host="0.0.0.0", port=8080, num_rounds=10, strategy=strategy).start()

On each client, use the server's **Tailscale address**:

.. code-block:: python

   FlowerClient(
       server_address="100.65.215.27:8080",   # Tailscale IP of the server
       data_path="data/site.csv",
   ).start()

Hardening
---------

- Restrict which machines may reach the server port with **Tailscale ACLs**.
- Use **device tags** to separate server and client roles.
- Use **ephemeral nodes** for temporary clients.
- For additional transport security, also enable TLS with
  ``FederatedServer(certificates=...)``.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Symptom
     - Check
   * - Client hangs at start-up
     - ``tailscale ping <server-ip>`` from the client. Make sure the server is
       already running and the port is right.
   * - Server never starts round 1
     - Fewer clients are connected than ``min_available_clients``.
   * - Per-client split settings are ignored
     - The key in ``client_fractions`` must equal the client name: its
       hostname, or ``MEDFL_AGENT_ID``.
