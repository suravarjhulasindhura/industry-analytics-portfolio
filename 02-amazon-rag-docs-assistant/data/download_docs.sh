#!/usr/bin/env bash
# Downloads the Amazon S3 Developer Guide source (CC BY-SA 4.0) used as the knowledge base.
set -euo pipefail
cd "$(dirname "$0")"
[ -d amazon-s3-developer-guide ] || git clone --depth 1 https://github.com/awsdocs/amazon-s3-developer-guide.git
