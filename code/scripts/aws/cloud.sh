#!/usr/bin/env bash
# Launch and manage the wall-sweep experiment machines on AWS from your own computer.
#
#   bash scripts/aws/cloud.sh init                 write scripts/aws/cloud.env (edit it once)
#   bash scripts/aws/cloud.sh setup                check the profile and role; create the SSH key,
#                                                  security group and S3 bucket if missing
#   bash scripts/aws/cloud.sh launch <jobs file>   start machines; each runs its jobs, copies the
#                                                  results to S3 and switches itself off
#   bash scripts/aws/cloud.sh status [jobs file]   running machines, and which jobs are done
#   bash scripts/aws/cloud.sh relaunch <jobs file> start machines only for unfinished jobs that
#                                                  are not running (after spot interruptions)
#   bash scripts/aws/cloud.sh ssh <name|id>        log in to a machine
#   bash scripts/aws/cloud.sh log <name|id>        follow a machine's progress log
#   bash scripts/aws/cloud.sh fetch                copy all results from S3 to results/round3
#   bash scripts/aws/cloud.sh stop-all             terminate every machine of this project
#   bash scripts/aws/cloud.sh user-data <jobs>     print the start-up script of the first machine
#
# Run from code/. Needs the AWS CLI v2 signed in with a profile that may use EC2, S3 and IAM.
# A jobs file has one job per line, "<name> <command>", run from ~/wallsweep/code on the
# machine; results go to results/round3/<name> and s3://<bucket>/<prefix>/<name>. Lines
# starting with # are ignored. PER_INSTANCE jobs share one machine, one after another.
# Settings live in scripts/aws/cloud.env (git-ignored; never put access keys in it).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$HERE/cloud.env"
TAG_PROJECT="wallsweep"

die() { echo "error: $*" >&2; exit 1; }

write_env() {
    [ -e "$ENV_FILE" ] && die "$ENV_FILE exists; edit it instead"
    cat > "$ENV_FILE" <<'EOF'
# Settings for scripts/aws/cloud.sh. Git-ignored. No access keys here: the AWS CLI profile
# holds the sign-in.
PROFILE=default                 # AWS CLI profile (aws configure list-profiles)
REGION=us-east-1
ROLE=CHANGE_ME                  # the IAM role (instance profile) machines run as; needs S3 access
BUCKET=CHANGE_ME                # S3 bucket for results; created by "setup" if missing
PREFIX=round3                   # folder inside the bucket
REF=round3                      # git branch, tag or commit every machine checks out
DRONE=cf2x                      # WALLSWEEP_DRONE on every machine (cf2x; x500 is future work)
INSTANCE_TYPE=c7a.8xlarge       # one type for every run (results drift between types)
SPOT=yes                        # yes: spot (cheaper, may be interrupted); no: on-demand
PER_INSTANCE=2                  # jobs per machine, run one after another (pilot: 3)
MAX_HOURS=14                    # each machine switches itself off after this, whatever happens
DISK_GB=30
KEY_NAME=wallsweep              # SSH key pair; saved as ~/.ssh/<KEY_NAME>-<REGION>.pem
SG_NAME=wallsweep-ssh           # security group allowing SSH from your current IP only
REPO=https://github.com/ravi1-7/msml642-wall-sweep-drone.git
EOF
    echo "wrote $ENV_FILE; fill in ROLE and BUCKET, then run: bash scripts/aws/cloud.sh setup"
}

load_env() {
    [ -f "$ENV_FILE" ] || die "no $ENV_FILE; run: bash scripts/aws/cloud.sh init"
    # shellcheck disable=SC1090
    . "$ENV_FILE"
    for v in PROFILE REGION ROLE BUCKET PREFIX REF DRONE INSTANCE_TYPE SPOT PER_INSTANCE \
             MAX_HOURS DISK_GB KEY_NAME SG_NAME REPO; do
        [ -n "${!v:-}" ] || die "$v is empty in $ENV_FILE"
    done
    [ "$ROLE" != CHANGE_ME ] && [ "$BUCKET" != CHANGE_ME ] || die "set ROLE and BUCKET in $ENV_FILE"
    KEY_FILE="$HOME/.ssh/${KEY_NAME}-${REGION}.pem"
    DEST="s3://$BUCKET/$PREFIX"
}

aw() { aws --profile "$PROFILE" --region "$REGION" "$@"; }

raw_url() {  # raw GitHub URL of a file at REF
    local path="${REPO#https://github.com/}"
    echo "https://raw.githubusercontent.com/${path%.git}/$REF/$1"
}

# ---------------------------------------------------------------------------------- setup

cmd_setup() {
    load_env
    echo "account: $(aw sts get-caller-identity --query Account --output text)  region: $REGION"

    if ! aw iam get-instance-profile --instance-profile-name "$ROLE" >/dev/null 2>&1; then
        aw iam get-role --role-name "$ROLE" >/dev/null || die "no role or instance profile named $ROLE"
        echo "creating instance profile $ROLE for role $ROLE"
        aw iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
        aw iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
        sleep 10
    fi
    echo "role: $ROLE ok"

    if ! aw s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
        echo "creating bucket $BUCKET"
        if [ "$REGION" = us-east-1 ]; then
            aw s3api create-bucket --bucket "$BUCKET" >/dev/null
        else
            aw s3api create-bucket --bucket "$BUCKET" \
                --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
        fi
        aw s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
            BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
    fi
    echo "bucket: $BUCKET ok"

    if ! aw ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
        [ -e "$KEY_FILE" ] && die "$KEY_FILE exists but AWS has no key $KEY_NAME; move the file away"
        mkdir -p "$HOME/.ssh"
        aw ec2 create-key-pair --key-name "$KEY_NAME" --key-type ed25519 \
            --query KeyMaterial --output text > "$KEY_FILE"
        chmod 400 "$KEY_FILE"
        echo "created key pair $KEY_NAME, saved to $KEY_FILE"
    fi
    [ -f "$KEY_FILE" ] || die "AWS has key $KEY_NAME but $KEY_FILE is missing; set another KEY_NAME"
    echo "key: $KEY_FILE ok"

    local vpc sg ip
    vpc=$(aw ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
    [ "$vpc" != None ] || die "no default VPC in $REGION"
    sg=$(aw ec2 describe-security-groups --filters Name=group-name,Values="$SG_NAME" Name=vpc-id,Values="$vpc" \
        --query 'SecurityGroups[0].GroupId' --output text)
    if [ "$sg" = None ]; then
        sg=$(aw ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$vpc" \
            --description "SSH to wall-sweep machines" --query GroupId --output text)
        echo "created security group $SG_NAME"
    fi
    ip=$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')
    aw ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 \
        --cidr "$ip/32" >/dev/null 2>&1 || true
    echo "security group: $SG_NAME ($sg), SSH from $ip ok"

    local code
    code=$([ "$SPOT" = yes ] && echo L-34B43A08 || echo L-1216C47A)
    local quota vcpu
    quota=$(aw service-quotas get-service-quota --service-code ec2 --quota-code "$code" \
        --query Quota.Value --output text 2>/dev/null || echo unknown)
    vcpu=$(aw ec2 describe-instance-types --instance-types "$INSTANCE_TYPE" \
        --query 'InstanceTypes[0].VCpuInfo.DefaultVCpus' --output text)
    echo "vCPU quota ($([ "$SPOT" = yes ] && echo spot || echo on-demand) standard): $quota;" \
         "$INSTANCE_TYPE has $vcpu vCPUs"
    if [ "$quota" != unknown ]; then
        echo "  -> at most $(( ${quota%.*} / vcpu )) machines at once"
    fi
    echo "setup done"
}

# ---------------------------------------------------------------------------------- jobs

read_jobs() {  # prints "name<TAB>command" lines
    local file="$1" name cmd n=0
    [ -f "$file" ] || die "no jobs file $file"
    while read -r name cmd; do
        case "$name" in ''|'#'*) continue ;; esac
        [ -n "$cmd" ] || die "job $name has no command"
        case "$name" in *[!A-Za-z0-9_.-]*) die "job name '$name': letters, digits, _ . - only";; esac
        printf '%s\t%s\n' "$name" "$cmd"
        n=$((n + 1))
    done < "$file"
    [ "$n" -gt 0 ] || die "no jobs in $file"
}

job_done() { aw s3 ls "$DEST/$1.done" >/dev/null 2>&1; }

running_jobs() {  # names of jobs on pending or running machines
    aw ec2 describe-instances \
        --filters Name=tag:Project,Values="$TAG_PROJECT" Name=instance-state-name,Values=pending,running \
        --query 'Reservations[].Instances[].Tags[?Key==`Jobs`].Value[]' --output text | tr '\t +' '\n\n\n'
}

user_data() {  # $1: jobs ("name<TAB>command" lines)
    local jobs="$1"
    cat <<EOF
#!/bin/bash
# Wall-sweep machine: set up, run the jobs, copy results to S3, switch off.
exec > >(tee -a /var/log/wallsweep.log) 2>&1
shutdown -h +$(( MAX_HOURS * 60 )) "wallsweep time limit"
TOKEN=\$(curl -fsS -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 600")
IID=\$(curl -fsS -H "X-aws-ec2-metadata-token: \$TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
echo "machine \$IID started \$(date -u)"
cat > /home/ubuntu/jobs.tsv <<'JOBS'
$jobs
JOBS
chown ubuntu:ubuntu /home/ubuntu/jobs.tsv
sudo -iu ubuntu env WALLSWEEP_DRONE='$DRONE' DEST='$DEST' REF='$REF' REPO='$REPO' bash <<'RUN'
set -uo pipefail
export PATH="\$HOME/.local/bin:\$PATH"
curl -fsSL '$(raw_url code/scripts/aws/setup_instance.sh)' -o "\$HOME/setup_instance.sh" || exit 1
REPO="\$REPO" bash "\$HOME/setup_instance.sh" "\$REF" || { echo "setup failed"; exit 1; }
cd "\$HOME/wallsweep/code"
while IFS=\$'\t' read -r name cmd; do
    [ -n "\$name" ] || continue
    if aws s3 ls "\$DEST/\$name.done" >/dev/null 2>&1; then echo "skip \$name (done)"; continue; fi
    echo "=== \$name: \$cmd (\$(date -u))"
    bash scripts/aws/run_with_sync.sh "\$DEST" "results/round3/\$name" bash -c "\$cmd" || echo "job \$name failed"
done < "\$HOME/jobs.tsv"
echo "all jobs finished \$(date -u)"
RUN
\$(command -v aws || echo /snap/bin/aws) s3 cp --only-show-errors /var/log/wallsweep.log "$DEST/logs/\$IID.log" || true
shutdown -h now
EOF
}

launch_group() {  # $1: group label, $2: jobs lines
    local label="$1" jobs="$2" names sg market=()
    names=$(printf '%s\n' "$jobs" | cut -f1 | paste -sd+ -)  # "+": commas break the CLI's tag syntax
    sg=$(aw ec2 describe-security-groups --filters Name=group-name,Values="$SG_NAME" \
        --query 'SecurityGroups[0].GroupId' --output text)
    [ "$sg" != None ] || die "no security group $SG_NAME; run setup"
    if [ "$SPOT" = yes ]; then
        market=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
    fi
    local ud
    ud=$(mktemp)
    user_data "$jobs" > "$ud"
    local id
    id=$(aw ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
        --key-name "$KEY_NAME" --security-group-ids "$sg" \
        --iam-instance-profile Name="$ROLE" \
        --instance-initiated-shutdown-behavior terminate \
        --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true}" \
        --metadata-options HttpTokens=required,HttpEndpoint=enabled \
        ${market[@]+"${market[@]}"} \
        --user-data "file://$ud" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=wallsweep-$label},{Key=Project,Value=$TAG_PROJECT},{Key=Jobs,Value=$names}]" \
        --query 'Instances[0].InstanceId' --output text)
    rm -f "$ud"
    echo "launched $id (wallsweep-$label): $names"
}

launch_jobs() {  # $1: jobs lines to launch
    local jobs="$1" n=0 group="" count=0
    [ -n "$jobs" ] || { echo "nothing to launch"; return; }
    AMI=$(aw ssm get-parameter --name \
        /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
        --query Parameter.Value --output text)
    echo "image: Ubuntu 24.04 ($AMI), $INSTANCE_TYPE, $([ "$SPOT" = yes ] && echo spot || echo on-demand)," \
         "drone $DRONE, ref $REF, $PER_INSTANCE jobs per machine"
    while IFS= read -r line; do
        group="${group:+$group
}$line"
        count=$((count + 1))
        if [ "$count" -eq "$PER_INSTANCE" ]; then
            n=$((n + 1)); launch_group "$(printf '%02d' $n)-$(date +%H%M%S)" "$group"; group=""; count=0
        fi
    done <<< "$jobs"
    if [ -n "$group" ]; then n=$((n + 1)); launch_group "$(printf '%02d' $n)-$(date +%H%M%S)" "$group"; fi
    echo "$n machine(s) launched. Watch with: bash scripts/aws/cloud.sh status <jobs file>"
}

check_ref() {
    GIT_TERMINAL_PROMPT=0 git ls-remote --exit-code "$REPO" "$REF" >/dev/null 2>&1 || \
        git ls-remote "$REPO" 2>/dev/null | grep -q "^$REF" || \
        die "REF=$REF is not on GitHub yet; push it first"
}

cmd_launch() {
    load_env
    local jobs
    jobs=$(read_jobs "${1:?usage: cloud.sh launch <jobs file>}")
    check_ref
    echo "$(printf '%s\n' "$jobs" | grep -c .) job(s) from $1"
    launch_jobs "$jobs"
}

cmd_relaunch() {
    load_env
    local file="${1:?usage: cloud.sh relaunch <jobs file>}" jobs running todo=""
    jobs=$(read_jobs "$file")
    check_ref
    running=$(running_jobs)
    while IFS=$'\t' read -r name cmd; do
        if job_done "$name"; then continue; fi
        if printf '%s\n' "$running" | grep -qx "$name"; then continue; fi
        todo="${todo:+$todo
}$name	$cmd"
    done <<< "$jobs"
    launch_jobs "$todo"
}

cmd_status() {
    load_env
    echo "machines:"
    aw ec2 describe-instances --filters Name=tag:Project,Values="$TAG_PROJECT" \
        Name=instance-state-name,Values=pending,running,stopping,shutting-down \
        --query 'Reservations[].Instances[].[InstanceId,State.Name,PublicIpAddress,LaunchTime,Tags[?Key==`Jobs`]|[0].Value]' \
        --output table
    if [ -n "${1:-}" ]; then
        local running
        running=$(running_jobs)
        echo "jobs:"
        read_jobs "$1" | while IFS=$'\t' read -r name _; do
            if job_done "$name"; then s=done
            elif printf '%s\n' "$running" | grep -qx "$name"; then s=running
            else s="not done (relaunch if no machine is on it)"; fi
            printf '  %-28s %s\n' "$name" "$s"
        done
    fi
}

find_ip() {  # $1: instance id, job name or Name tag
    local q="$1" ip
    ip=$(aw ec2 describe-instances --filters Name=tag:Project,Values="$TAG_PROJECT" \
        Name=instance-state-name,Values=running \
        --query "Reservations[].Instances[?InstanceId=='$q' || contains(Tags[?Key=='Jobs']|[0].Value, '$q') || Tags[?Key=='Name']|[0].Value=='$q'].PublicIpAddress | [] | [0]" \
        --output text)
    [ -n "$ip" ] && [ "$ip" != None ] || die "no running machine matches $q"
    echo "$ip"
}

cmd_ssh() {
    load_env
    local ip
    ip=$(find_ip "${1:?usage: cloud.sh ssh <job name | instance id>}")
    exec ssh -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new "ubuntu@$ip"
}

cmd_log() {
    load_env
    local ip
    ip=$(find_ip "${1:?usage: cloud.sh log <job name | instance id>}")
    exec ssh -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new "ubuntu@$ip" tail -n 50 -f /var/log/wallsweep.log
}

cmd_fetch() {
    load_env
    mkdir -p results/round3
    aw s3 sync "$DEST" results/round3
    echo "results in results/round3"
}

cmd_stop_all() {
    load_env
    local ids
    ids=$(aw ec2 describe-instances --filters Name=tag:Project,Values="$TAG_PROJECT" \
        Name=instance-state-name,Values=pending,running,stopping \
        --query 'Reservations[].Instances[].InstanceId' --output text)
    [ -n "$ids" ] || { echo "no machines running"; return; }
    echo "terminating: $ids"
    read -r -p "type yes to confirm: " ok
    [ "$ok" = yes ] || die "cancelled"
    # shellcheck disable=SC2086
    aw ec2 terminate-instances --instance-ids $ids --query 'TerminatingInstances[].InstanceId' --output text
}

case "${1:-}" in
    init) write_env ;;
    setup) cmd_setup ;;
    launch) shift; cmd_launch "$@" ;;
    relaunch) shift; cmd_relaunch "$@" ;;
    status) shift; cmd_status "$@" ;;
    ssh) shift; cmd_ssh "$@" ;;
    log) shift; cmd_log "$@" ;;
    fetch) cmd_fetch ;;
    stop-all) cmd_stop_all ;;
    user-data) shift; load_env; user_data "$(read_jobs "${1:?usage: cloud.sh user-data <jobs file>}" | head -n "$PER_INSTANCE")" ;;
    *) sed -n '2,23p' "$0"; exit 1 ;;
esac
