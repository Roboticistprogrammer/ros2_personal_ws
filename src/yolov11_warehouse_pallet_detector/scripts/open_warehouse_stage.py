"""Open a warehouse USD stage in Isaac Sim and enable the ROS 2 bridge."""

import os

import omni.usd


DEFAULT_WAREHOUSE_USD = (
    '/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd'
)


def _resolve_usd_path(raw_path: str) -> str:
    """Resolve an NVIDIA Isaac asset-relative path or return absolute paths as-is."""
    cleaned = raw_path.strip()
    if cleaned.startswith(('omniverse://', 'http://', 'https://', 'file://')):
        return cleaned
    if os.path.exists(cleaned) or (len(cleaned) >= 2 and cleaned[1] == ':'):
        return cleaned

    if cleaned.startswith('/Isaac/'):
        from isaacsim.storage.native import get_assets_root_path

        assets_root = get_assets_root_path()
        if not assets_root:
            raise RuntimeError(
                'Could not resolve Isaac Sim assets root path. '
                'Set WAREHOUSE_USD to a full local or Omniverse USD path.'
            )
        return assets_root.rstrip('/') + cleaned

    return cleaned


def main():
    """Enable ROS 2 bridge and open WAREHOUSE_USD (defaults to Carter Warehouse)."""
    try:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension('isaacsim.ros2.bridge')
    except Exception:
        pass

    raw_usd = os.environ.get('WAREHOUSE_USD', DEFAULT_WAREHOUSE_USD)
    if not raw_usd:
        raw_usd = DEFAULT_WAREHOUSE_USD

    resolved_usd = _resolve_usd_path(raw_usd)
    print(f'Opening warehouse USD stage: {resolved_usd}')
    omni.usd.get_context().open_stage(resolved_usd)


main()
