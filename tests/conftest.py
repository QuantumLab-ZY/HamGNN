def pytest_configure(config):
    config.addinivalue_line("markers", "native: compiles openmx_postprocess (slow)")
