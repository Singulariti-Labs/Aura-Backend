-- All keys share one Redis Cluster hash slot. Only the owner can release
-- or promote a task. The shared indexes expire together after total shutdown.
local tasks, chats, users, leases, running, queue = unpack(KEYS)
local op, owner = ARGV[1], ARGV[2]
local perUser, capacity, queueLimit = tonumber(ARGV[3]), tonumber(ARGV[4]), tonumber(ARGV[5])
local now = tonumber(redis.call('TIME')[1])
local function chatKey(user, chat)
    return cjson.encode({user, chat})
end
local function lookup(id)
    local raw = redis.call('HGET', tasks, id)
    if raw then return cjson.decode(raw) end
end
local function release(id, task)
    redis.call('HDEL', tasks, id)
    redis.call('HDEL', chats, chatKey(task[1], task[2]))
    redis.call('ZREM', leases, id)
    if task[3] == 'running' then
        if redis.call('HINCRBY', users, task[1], -1) == 0 then
            redis.call('HDEL', users, task[1])
        end
    end
    if task[4] == owner then
        redis.call('SREM', running, id)
        redis.call('LREM', queue, 1, id)
    end
end
-- Reap crashed workers before admission. Their local indexes expire by TTL.
for _, id in ipairs(redis.call('ZRANGEBYSCORE', leases, '-inf', now)) do
    local task = lookup(id)
    if task then release(id, task) end
end
local function touch()
    for _, key in ipairs(KEYS) do redis.call('EXPIRE', key, 120) end
end
local function eligible(user)
    return redis.call('SCARD', running) < capacity and
        tonumber(redis.call('HGET', users, user) or '0') < perUser
end
local function run(id, task)
    task[3] = 'running'
    redis.call('SADD', running, id)
    redis.call('HINCRBY', users, task[1], 1)
    redis.call('HSET', tasks, id, cjson.encode(task))
end
local id = ARGV[6]
if op == 'get' then
    return redis.call('HGET', tasks, id)
elseif op == 'submit' then
    local user, chat = ARGV[7], ARGV[8]
    if lookup(id) then return {'rejected', 'duplicate_task_id', id} end
    local key = chatKey(user, chat)
    local conflict = redis.call('HGET', chats, key)
    if conflict then return {'rejected', 'chat_already_running', conflict} end
    local task = {user, chat, 'queued', owner}
    if eligible(user) then
        run(id, task)
    elseif redis.call('LLEN', queue) >= queueLimit then
        return {'rejected', 'queue_full'}
    else
        redis.call('RPUSH', queue, id)
        redis.call('HSET', tasks, id, cjson.encode(task))
    end
    redis.call('HSET', chats, key, id)
    redis.call('ZADD', leases, now + 60, id)
    touch()
    return {task[3]}
elseif op == 'renew' then
    local lost = {}
    for i = 6, #ARGV do
        local task = lookup(ARGV[i])
        if task and task[4] == owner then
            redis.call('ZADD', leases, now + 60, ARGV[i])
        else
            table.insert(lost, ARGV[i])
        end
    end
    if #ARGV > 5 then touch() end
    return lost
elseif op == 'close' then
    for _, list in ipairs({redis.call('SMEMBERS', running), redis.call('LRANGE', queue, 0, -1)}) do
        for _, item in ipairs(list) do
            local task = lookup(item)
            if task and task[4] == owner then release(item, task) end
        end
    end
    return {}
end

-- A peer may have reaped an expired lease from the shared indexes.
for _, item in ipairs(redis.call('SMEMBERS', running)) do
    local task = lookup(item)
    if not task or task[4] ~= owner then redis.call('SREM', running, item) end
end
local result = {}
if op == 'poll' then
    for i = 6, #ARGV do
        if redis.call('SISMEMBER', running, ARGV[i]) == 1 then
            table.insert(result, ARGV[i])
        end
    end
end
if op == 'finish' then
    local task = lookup(id)
    if not task or task[4] ~= owner then return {0} end
    release(id, task)
    table.insert(result, 1)
end
if redis.call('SCARD', running) < capacity then
    for _, item in ipairs(redis.call('LRANGE', queue, 0, -1)) do
        if redis.call('SCARD', running) >= capacity then break end
        local task = lookup(item)
        if not task or task[4] ~= owner then
            redis.call('LREM', queue, 1, item)
        elseif eligible(task[1]) then
            redis.call('LREM', queue, 1, item)
            run(item, task)
            table.insert(result, item)
        end
    end
end
if #result > 0 then touch() end
return result
